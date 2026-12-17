"""bin/arbiter-switch and bin/arbiter-mode, against a fake systemctl and fake router and backend servers.

Nothing here starts llama-server or touches the real units: systemctl is a script that keeps
state in a directory and logs its calls, and the router and backend are two HTTP servers in
this process. The servers read profile.active to decide what they answer, as the real ones
would after a restart.
"""
import fcntl
import json
import os
import signal
import subprocess
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

FAKE_SYSTEMCTL = r'''#!/bin/bash
# usage: systemctl --user <verb> <unit> ; state in $FAKE_STATE
shift
verb=$1; unit=${2:-}
printf '%s %s marker=%s\n' "$verb" "$unit" "$([ -e "$FAKE_MARK" ] && echo yes || echo no)" >> "$FAKE_STATE/calls.log"
case $verb in
  is-active) cat "$FAKE_STATE/$unit" 2>/dev/null || echo inactive ;;
  show) cat "$FAKE_STATE/show-${!#}" 2>/dev/null ;;      # show -p PROP [--value] UNIT: the last word names the file
  stop)
    if [ -e "$FAKE_STATE/stop-hangs" ]; then rm "$FAKE_STATE/stop-hangs"; sleep 5; fi
    if [ -e "$FAKE_STATE/stop-fails" ]; then echo "Job failed" >&2; exit 1; fi
    echo inactive > "$FAKE_STATE/$unit" ;;
  start)
    if [ -e "$FAKE_STATE/start-hangs" ]; then rm "$FAKE_STATE/start-hangs"; sleep 30; fi
    [ -e "$FAKE_STATE/night-on-start" ] && echo active > "$FAKE_STATE/llm-night.service"
    if [ -e "$FAKE_STATE/start-fails-for" ] && [ "$(head -1 "$ARBITER_ROOT/profile.active" 2>/dev/null)" = "$(cat "$FAKE_STATE/start-fails-for")" ]; then
      echo "Job failed" >&2; echo failed > "$FAKE_STATE/$unit"; exit 1
    fi
    [ -e "$FAKE_STATE/trip-on-start-for" ] && [ "$(head -1 "$ARBITER_ROOT/profile.active")" = "$(cat "$FAKE_STATE/trip-on-start-for")" ] && echo "vram" > "$ARBITER_GUARD_FILE"
    echo active > "$FAKE_STATE/$unit" ;;
esac
'''

PROFILE = """PROFILE_DESC="test profile {name}"
PROFILE_READY={ready}
ALIAS={role},{name}
MODEL_Q8={model}
DRAFT_MODE=none
N_CPU_MOE={moe}
CTX={ctx}
"""


class World(BaseHTTPRequestHandler):
    """Both servers. What they say depends on the profile.active the test root holds."""
    root = None
    bad = set()
    busy = 0

    def log_message(self, *a):
        pass

    def profile(self):
        f = Path(self.root) / "profile.active"
        return f.read_text().strip() if f.exists() else ""

    def alias(self):
        for line in (Path(self.root) / "profiles" / f"{self.profile()}.sh").read_text().splitlines():
            if line.startswith("ALIAS="):
                return line[6:].split(",")[0]
        return "coder"

    def aliases(self):
        for line in (Path(self.root) / "profiles" / f"{self.profile()}.sh").read_text().splitlines():
            if line.startswith("ALIAS="):
                return line[6:].split(",")
        return ["coder"]

    def send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/router/json":
            return self.send(200, {"backends": [{"name": "solo", "busy": type(self).busy, "up": True}]})
        if self.path == "/health":
            return self.send(200, {"status": "ok"})
        if self.path == "/v1/models":
            names = self.aliases()
            return self.send(200, {"data": [{"id": sorted(names)[0], "aliases": names}]})
        if self.path == "/props":
            return self.send(200, {"model_alias": self.alias()})
        self.send(404, {})

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path == "/v1/chat/completions":
            if self.profile() in type(self).bad:
                return self.send(500, {"error": "broken model"})
            return self.send(200, {"choices": [{"message": {"content": "ok"}}]})
        self.send(404, {})


class SwitchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        t = self.t = Path(self.tmp.name)
        self.root = t / "root"
        (self.root / "profiles").mkdir(parents=True)
        (self.root / "bin").symlink_to(REPO / "bin")
        (self.root / "stop-all.sh").symlink_to(REPO / "stop-all.sh")
        self.run_dir = t / "run"
        (self.run_dir / "slots").mkdir(parents=True)
        (self.run_dir / "blocks").mkdir()
        (self.run_dir / "slots/old.park").write_text("cache of good")
        (self.run_dir / "blocks/blk.park").write_text("block of good")
        self.state = t / "state"
        self.state.mkdir()
        for unit, st in (("llama-arbiter.service", "active"), ("llm-guard.service", "active")):
            (self.state / unit).write_text(st)
        self.server_bin = t / "llama-server"
        self.server_bin.write_text("#!/bin/sh\n")
        self.server_bin.chmod(0o755)

        class H(World):
            pass
        H.root, H.bad, H.busy = str(self.root), set(), 0
        self.world = H
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"

        self.make_profile("good", "coder")
        self.make_profile("next", "coder", moe=30)
        self.make_profile("heavy-one", "heavy", ctx=16384)
        self.make_profile("unready", "coder", ready=0)
        self.make_profile("nomodel", "coder", model=str(t / "missing.gguf"))
        (self.root / "profile.active").write_text("good\n")

        (t / "config.sh").write_text(
            f"export RUN={self.run_dir}\nexport SERVER_MTP={self.server_bin}\nexport ROUTER_PORT=1\n"
            f"export THREADS=2 NUMA_MODE=off VISION=0\nexport ROUTER_BACKENDS={t / 'backends.json'}\n")
        self.set_row_model(None)
        systemctl = t / "systemctl"
        systemctl.write_text(FAKE_SYSTEMCTL)
        systemctl.chmod(0o755)
        self.guard = t / "GUARD_TRIPPED"
        self.wd = t / "wd"
        self.lock = t / "oc-local.lock"
        self.env = {**os.environ, "HOME": str(t), "ARBITER_ROOT": str(self.root), "CONFIG_LOCAL": str(t / "config.sh"),
                    "ARBITER_PROFILES_DIR": str(self.root / "profiles"), "ARBITER_SYSTEMCTL": str(systemctl),
                    "ARBITER_ROUTER_URL": self.url, "ARBITER_BACKEND_URL": self.url, "ARBITER_GUARD_FILE": str(self.guard),
                    "ARBITER_WATCHDOG_STATE_DIR": str(self.wd), "ARBITER_LOCAL_LOCK": str(self.lock),
                    "ARBITER_BACKUP_DIR": str(t / "backups"), "ARBITER_HEALTH_WAIT": "2", "ARBITER_START_TIMEOUT": "20",
                    "ARBITER_STOP_TIMEOUT": "20", "FAKE_STATE": str(self.state), "FAKE_MARK": str(self.wd / "SWITCHING"),
                    "ARBITER_MIN_FREE_GB": "0", "ARBITER_NIGHT_MARK": str(t / "prod-stopped"),
                    "ARBITER_LEGACY_PROFILE": "good", "ARBITER_HEAVY_PROFILE": "heavy-one", "ARBITER_GUARD_UNIT": "llm-guard.service"}
        self.env.pop("ARBITER_PROFILE", None)

    def set_row_model(self, model):
        """The one backend row of the table, with the model it serves (a row names one model)."""
        row = {"name": "solo", "url": self.url, "pref": 0, "prefill": True, "generate": True, "node": 0,
               "launch": "qwen-mtp.sh"}
        if model:
            row["model"] = model
        (self.t / "backends.json").write_text(json.dumps([row]))

    def make_profile(self, name, role, ready=1, model=None, moe=28, ctx=32768):
        m = model or str(self.t / f"{name}.gguf")
        if not model:
            Path(m).write_text("weights")
        (self.root / "profiles" / f"{name}.sh").write_text(
            PROFILE.format(name=name, role=role, ready=ready, model=m, moe=moe, ctx=ctx))

    def switch(self, *args, **extra):
        done = subprocess.run([str(REPO / "bin/arbiter-switch"), *args], env={**self.env, **extra},
                              capture_output=True, text=True, timeout=120)
        return done.returncode, done.stdout + done.stderr

    def calls(self):
        f = self.state / "calls.log"
        return [l for l in f.read_text().splitlines() if not l.startswith(("is-active", "show"))] if f.exists() else []

    def active(self):
        return (self.root / "profile.active").read_text().strip()

    def only_backup(self):
        found = sorted((self.t / "backups").glob("*"))
        self.assertEqual(len(found), 1, found)
        return found[0]


class DryRun(SwitchTest):
    def test_a_dry_run_prints_the_diff_and_changes_nothing(self):
        code, out = self.switch("next")
        self.assertEqual(code, 0, out)
        self.assertIn("--n-cpu-moe 28", out)
        self.assertIn("+--n-cpu-moe 30", out)
        self.assertIn("no problems found", out)
        self.assertEqual(self.active(), "good")
        self.assertEqual(self.calls(), [])
        self.assertFalse((self.t / "backups").exists())
        self.assertTrue((self.run_dir / "slots/old.park").exists())

    def test_a_dry_run_says_what_it_would_refuse(self):
        code, out = self.switch("unready")
        self.assertEqual(code, 0)
        self.assertIn("would refuse", out)
        self.assertIn("is not ready", out)

    def test_list_and_status(self):
        code, out = self.switch("--list")
        self.assertIn("unready", out)
        self.assertIn("NOT READY", out)
        code, out = self.switch("--status")
        self.assertIn("profile.active: good", out)

    def test_an_unknown_profile_is_refused(self):
        code, out = self.switch("nope")
        self.assertEqual(code, 1)
        self.assertIn("no profile 'nope'", out)


class Apply(SwitchTest):
    def test_a_switch_stops_swaps_the_caches_writes_starts_and_checks(self):
        code, out = self.switch("next", "--apply")
        self.assertEqual(code, 0, out)
        self.assertIn("DONE: 'next' serves", out)
        self.assertEqual(self.active(), "next")
        self.assertEqual([c.split()[0] for c in self.calls()], ["stop", "start"])
        # the watchdog marker was there while the unit was touched
        self.assertTrue(all("marker=yes" in c for c in self.calls()), self.calls())
        self.assertFalse((self.wd / "SWITCHING").exists())
        # a cache of one model is no use to another: set aside, not deleted
        self.assertEqual((self.run_dir / "slots.good/old.park").read_text(), "cache of good")
        self.assertEqual((self.run_dir / "blocks.good/blk.park").read_text(), "block of good")
        self.assertFalse((self.run_dir / "slots/old.park").exists())
        self.assertEqual((self.root / "profile.normal").read_text().strip(), "next")
        backup = self.only_backup()
        self.assertEqual((backup / "profile.active").read_text().strip(), "good")
        self.assertEqual(json.loads((backup / "manifest.json").read_text())["old"], "good")
        self.assertIn(f"--rollback {backup}", out)

    def test_heavy_does_not_become_the_normal_profile(self):
        (self.root / "profile.normal").write_text("good\n")
        code, out = self.switch("heavy-one", "--apply")
        self.assertEqual(code, 0, out)
        self.assertEqual((self.root / "profile.normal").read_text().strip(), "good")
        self.assertIn("alias 'heavy'", out)

    def test_the_old_caches_come_back_when_the_old_model_does(self):
        self.assertEqual(self.switch("next", "--apply")[0], 0)
        (self.run_dir / "slots").mkdir(exist_ok=True)
        (self.run_dir / "slots/new.park").write_text("cache of next")
        self.assertEqual(self.switch("good", "--apply")[0], 0)
        self.assertEqual((self.run_dir / "slots/old.park").read_text(), "cache of good")
        self.assertEqual((self.run_dir / "slots.next/new.park").read_text(), "cache of next")

    def test_the_same_profile_is_a_no_op(self):
        code, out = self.switch("good", "--apply")
        self.assertEqual(code, 0)
        self.assertIn("already the active profile", out)
        self.assertEqual(self.calls(), [])

    def test_identical_command_lines_need_no_restart(self):
        (self.root / "profile.active").unlink()
        (self.root / "profiles/same.sh").write_text((self.root / "profiles/good.sh").read_text())
        # config.local.sh alone and profile 'same' build the same command line only if the
        # alias matches, so give the test config the profile's alias
        self.set_row_model("good")
        (self.t / "config.sh").write_text((self.t / "config.sh").read_text() +
                                          "export MODEL_Q8=%s\nexport N_CPU_MOE=28 CTX=32768 DRAFT_MODE=none\n" % (self.t / "good.gguf"))
        code, out = self.switch("same", "--apply")
        self.assertEqual(code, 0, out)
        self.assertIn("no restart", out)
        self.assertEqual(self.calls(), [])
        self.assertEqual(self.active(), "same")

    def test_a_stopped_unit_gets_files_but_is_not_started(self):
        (self.state / "llama-arbiter.service").write_text("inactive")
        code, out = self.switch("next", "--apply")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.active(), "next")
        self.assertEqual(self.calls(), [])
        self.assertTrue((self.run_dir / "slots.good/old.park").exists())


class Refusals(SwitchTest):
    def refused(self, *args, why):
        code, out = self.switch(*args, "--apply")
        self.assertEqual(code, 1, out)
        self.assertIn(why, out)
        self.assertEqual(self.active(), "good")
        self.assertEqual(self.calls(), [], "a refused switch must not touch the unit")
        self.assertTrue((self.run_dir / "slots/old.park").exists())

    def test_while_the_night_rig_runs(self):
        (self.state / "llm-night.service").write_text("active")
        self.refused("next", why="llm-night.service is running")

    def test_while_a_night_job_runs(self):
        (self.state / "llm-night-job.service").write_text("activating")
        self.refused("next", why="llm-night-job.service is running")

    def test_without_the_guard(self):
        (self.state / "llm-guard.service").write_text("inactive")
        self.refused("next", why="llm-guard.service is not active")

    def test_after_a_guard_trip(self):
        self.guard.write_text("vram")
        self.refused("next", why="llm-guard tripped")

    def test_a_profile_with_todo_values(self):
        self.refused("unready", why="is not ready")

    def test_a_missing_model_file(self):
        self.refused("nomodel", why="missing file")

    def test_a_busy_router(self):
        self.world.busy = 1
        self.refused("next", why="the router is busy")

    def test_a_held_local_model_lock(self):
        self.lock.write_text("")
        with open(self.lock, "a") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            self.refused("next", why="local-model lock is held")


class NightRig(SwitchTest):
    """Review B1: the switch and the night rig never load a model at once."""

    def night_in(self, minutes):
        when = time.strftime("%a %Y-%m-%d %H:%M:%S %Z", time.localtime(time.time() + minutes * 60))
        (self.state / "show-llm-night.timer").write_text(f"NextElapseUSecRealtime={when}\n")

    def test_it_refuses_within_the_window_before_the_night_timer(self):
        self.night_in(3)
        self.refused("next", why="llm-night.timer fires at")

    def test_it_refuses_a_dry_run_too_with_the_reason(self):
        self.night_in(3)
        code, out = self.switch("next")
        self.assertIn("would refuse", out)
        self.assertIn("llm-night.timer fires at", out)

    def test_it_switches_when_the_night_timer_is_hours_away(self):
        self.night_in(600)
        code, out = self.switch("next", "--apply")
        self.assertEqual(code, 0, out)

    def test_it_refuses_while_the_rig_has_prod_stopped(self):
        (self.t / "prod-stopped").write_text("stopped at night")
        self.refused("next", why="the night rig has stopped prod")

    def test_it_refuses_while_the_rig_is_winding_down(self):
        (self.state / "llm-night.service").write_text("deactivating")
        self.refused("next", why="llm-night.service is running (deactivating)")

    def test_the_rollback_does_not_load_the_old_model_beside_the_rig(self):
        # the rig fires while the new model loads; the chat check then fails and the switch rolls back
        (self.state / "night-on-start").write_text("")
        self.world.bad.add("next")
        code, out = self.switch("next", "--apply")
        self.assertEqual(code, 4, out)
        self.assertIn("the night rig", out)
        self.assertIn("NOT started", out)
        self.assertEqual([c.split()[0] for c in self.calls()].count("start"), 1, self.calls())
        self.assertEqual(self.active(), "good")      # the files are back as before
        self.assertEqual((self.run_dir / "slots/old.park").read_text(), "cache of good")

    def test_a_rollback_by_hand_does_not_start_while_the_rig_runs(self):
        self.assertEqual(self.switch("next", "--apply")[0], 0)
        (self.state / "llm-night.service").write_text("activating")
        code, out = self.switch("--rollback", str(self.only_backup()))
        self.assertEqual(code, 1, out)
        self.assertEqual(self.active(), "next")

    def test_a_held_switch_lock_refuses_a_second_switch_before_it_reads_anything(self):
        # S4. The night runner holds the same lock for a whole run.
        self.wd.mkdir(parents=True, exist_ok=True)
        with open(self.wd / "switch.lock", "a") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            code, out = self.switch("next", "--apply")
            self.assertEqual(code, 1, out)
            self.assertIn("holds", out)
            self.assertEqual(self.calls(), [])
            self.assertFalse((self.t / "backups").exists())
            code, out = self.switch("--rollback", str(self.t))
            self.assertEqual(code, 1)

    def refused(self, *args, why):
        code, out = self.switch(*args, "--apply")
        self.assertEqual(code, 1, out)
        self.assertIn(why, out)
        self.assertEqual(self.active(), "good")
        self.assertEqual(self.calls(), [], "a refused switch must not touch the unit")


class Hardening(SwitchTest):
    """Review S1 to S10."""

    def test_s3_a_stop_that_times_out_rolls_back_instead_of_a_traceback(self):
        (self.state / "stop-hangs").write_text("")
        code, out = self.switch("next", "--apply", ARBITER_STOP_TIMEOUT="1")
        self.assertEqual(code, 3, out)
        self.assertNotIn("Traceback", out)
        self.assertIn("did not finish", out)
        self.assertEqual((self.state / "llama-arbiter.service").read_text().strip(), "active")
        self.assertEqual(self.active(), "good")
        self.assertEqual((self.run_dir / "slots/old.park").read_text(), "cache of good")

    def test_s3_sigterm_while_the_model_loads_rolls_back(self):
        (self.state / "start-hangs").write_text("")
        proc = subprocess.Popen([str(REPO / "bin/arbiter-switch"), "next", "--apply"], env=self.env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        deadline = time.time() + 30
        while time.time() < deadline and not (self.calls() and any(c.startswith("start") for c in self.calls())):
            time.sleep(0.1)
        proc.send_signal(signal.SIGTERM)
        out, _ = proc.communicate(timeout=60)
        self.assertEqual(proc.returncode, 3, out)
        self.assertIn("interrupted by SIGTERM", out)
        self.assertEqual(self.active(), "good")
        self.assertEqual((self.run_dir / "slots/old.park").read_text(), "cache of good")
        self.assertEqual((self.state / "llama-arbiter.service").read_text().strip(), "active")
        self.assertFalse((self.wd / "SWITCHING").exists())

    def test_s3_a_signal_before_the_unit_is_touched_changes_nothing(self):
        # the router is busy and --wait-idle waits: the switch has done nothing yet
        self.world.busy = 1
        proc = subprocess.Popen([str(REPO / "bin/arbiter-switch"), "next", "--apply", "--wait-idle", "30"], env=self.env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        time.sleep(1.5)
        proc.send_signal(signal.SIGINT)
        out, _ = proc.communicate(timeout=30)
        self.assertEqual(proc.returncode, 1, out)
        self.assertEqual(self.calls(), [])
        self.assertEqual(self.active(), "good")

    def test_s1_a_failed_stop_does_not_swap_directories_nobody_moved(self):
        (self.run_dir / "slots.next").mkdir()
        (self.run_dir / "slots.next/other.park").write_text("heavy cache of an earlier session")
        (self.state / "stop-fails").write_text("")
        code, out = self.switch("next", "--apply")
        self.assertEqual(code, 3, out)
        self.assertEqual((self.run_dir / "slots/old.park").read_text(), "cache of good")
        self.assertEqual((self.run_dir / "slots.next/other.park").read_text(), "heavy cache of an earlier session")
        self.assertNotIn("ROLLBACK FAILED", out)

    def test_s1_the_rollback_undoes_only_what_moved_when_slots_moved_and_blocks_failed(self):
        (self.run_dir / "blocks.good").mkdir()
        (self.run_dir / "blocks.good/leftover").write_text("x")
        code, out = self.switch("next", "--apply")
        self.assertEqual(code, 3, out)
        self.assertIn("could not set the files", out)
        self.assertEqual((self.run_dir / "slots/old.park").read_text(), "cache of good")
        self.assertEqual((self.run_dir / "blocks/blk.park").read_text(), "block of good")
        self.assertFalse((self.run_dir / "slots.good").exists())

    def test_s2_it_will_not_move_caches_that_belong_to_another_model(self):
        (self.run_dir / "cache.owner").write_text("something-else\n")
        code, out = self.switch("next", "--apply")
        self.assertEqual(code, 3, out)
        self.assertIn("belong to 'something-else'", out)
        self.assertEqual((self.run_dir / "slots/old.park").read_text(), "cache of good")

    def test_s2_the_owner_follows_the_switch_and_the_rollback(self):
        self.assertEqual(self.switch("next", "--apply")[0], 0)
        self.assertEqual((self.run_dir / "cache.owner").read_text().split("\n")[0], "next")
        self.assertEqual(self.switch("--rollback", str(self.only_backup()))[0], 0)
        self.assertFalse((self.run_dir / "cache.owner").exists())

    def test_s5_a_unit_that_is_starting_is_refused(self):
        (self.state / "llama-arbiter.service").write_text("activating")
        code, out = self.switch("next", "--apply")
        self.assertEqual(code, 1, out)
        self.assertIn("is activating", out)
        self.assertEqual(self.active(), "good")

    def test_s6_an_old_backup_is_not_rolled_back_over_a_later_switch(self):
        self.assertEqual(self.switch("next", "--apply")[0], 0)
        first = self.only_backup()
        self.assertEqual(self.switch("heavy-one", "--apply")[0], 0)
        code, out = self.switch("--rollback", str(first))
        self.assertEqual(code, 1, out)
        self.assertIn("a later switch happened", out)
        self.assertEqual(self.active(), "heavy-one")

    def test_s8_not_enough_free_disk_is_refused(self):
        code, out = self.switch("next", "--apply", ARBITER_MIN_FREE_GB="100000000")
        self.assertEqual(code, 1, out)
        self.assertIn("GB free", out)

    def test_s8_too_many_caches_set_aside_is_refused(self):
        (self.run_dir / "slots.old-model").mkdir()
        (self.run_dir / "slots.old-model/big").write_bytes(b"x" * 1024 * 1024)
        code, out = self.switch("next", "--apply", ARBITER_ASIDE_MAX_GB="0.0005")
        self.assertEqual(code, 1, out)
        self.assertIn("set aside", out)

    def test_s9_the_alias_check_is_membership_not_order(self):
        # llama-server reports the alphabetically first alias as the id: 'aa' sorts before 'coder'
        self.make_profile("aa", "coder")
        code, out = self.switch("aa", "--apply")
        self.assertEqual(code, 0, out)

    def test_s10_prod_running_something_else_forces_a_restart(self):
        (self.root / "profile.active").unlink()
        (self.root / "profiles/same.sh").write_text((self.root / "profiles/good.sh").read_text())
        self.set_row_model("good")
        (self.t / "config.sh").write_text((self.t / "config.sh").read_text() +
                                          "export MODEL_Q8=%s\nexport N_CPU_MOE=28 CTX=32768 DRAFT_MODE=none\n" % (self.t / "good.gguf"))
        running = self.t / "running.json"
        running.write_text(json.dumps([[str(self.server_bin), "--model", "/some/other.gguf", "--ctx-size", "999"]]))
        code, out = self.switch("same", "--apply", ARBITER_RUNNING_JSON=str(running))
        self.assertEqual(code, 0, out)
        self.assertNotIn("no restart", out)
        self.assertEqual([c.split()[0] for c in self.calls()], ["stop", "start"])

    def test_nit_an_exported_profile_variable_does_not_change_the_diff(self):
        code, out = self.switch("next", CTX="4096")
        self.assertNotIn("4096", out)

    def test_nit_a_refused_attempt_leaves_no_backup(self):
        self.world.busy = 1
        code, out = self.switch("next", "--apply", "--wait-idle", "1")
        self.assertNotEqual(code, 0)
        self.assertFalse((self.t / "backups").exists())


class Failures(SwitchTest):
    def assert_back_to_good(self):
        self.assertEqual(self.active(), "good")
        self.assertEqual((self.run_dir / "slots/old.park").read_text(), "cache of good")
        self.assertEqual((self.run_dir / "blocks/blk.park").read_text(), "block of good")
        self.assertFalse((self.wd / "SWITCHING").exists())

    def test_a_failed_chat_check_rolls_back_and_restarts_the_old_model(self):
        self.world.bad.add("next")
        code, out = self.switch("next", "--apply")
        self.assertEqual(code, 3, out)
        self.assertIn("ROLLBACK", out)
        self.assertIn("rolled back: 'good' serves again", out)
        self.assertEqual([c.split()[0] for c in self.calls()], ["stop", "start", "stop", "start"])
        self.assert_back_to_good()

    def test_a_start_that_fails_rolls_back(self):
        (self.state / "start-fails-for").write_text("next")
        code, out = self.switch("next", "--apply")
        self.assertEqual(code, 3, out)
        self.assertIn("start failed", out)
        self.assert_back_to_good()

    def test_a_guard_trip_restores_the_files_and_does_not_restart_into_it(self):
        (self.state / "trip-on-start-for").write_text("next")
        code, out = self.switch("next", "--apply")
        self.assertEqual(code, 4, out)
        self.assertIn("llm-guard has tripped", out)
        self.assertIn(f"rm {self.guard}", out)
        self.assertEqual([c.split()[0] for c in self.calls()].count("start"), 1)
        self.assert_back_to_good()

    def test_a_rollback_that_cannot_restart_says_so(self):
        self.world.bad.update({"next", "good"})
        code, out = self.switch("next", "--apply")
        self.assertEqual(code, 4, out)
        self.assertIn("ROLLBACK FAILED", out)
        self.assertEqual(self.active(), "good")      # the files are right even so

    def test_the_printed_rollback_command_undoes_a_good_switch(self):
        self.assertEqual(self.switch("next", "--apply")[0], 0)
        (self.run_dir / "slots").mkdir(exist_ok=True)
        (self.run_dir / "slots/new.park").write_text("cache of next")
        backup = self.only_backup()
        code, out = self.switch("--rollback", str(backup))
        self.assertEqual(code, 0, out)
        self.assertEqual(self.active(), "good")
        self.assertEqual((self.run_dir / "slots/old.park").read_text(), "cache of good")
        self.assertEqual((self.run_dir / "slots.next/new.park").read_text(), "cache of next")
        self.assertIn("rolled back: 'good' serves again", out)

    def test_a_rollback_refuses_while_the_night_rig_runs(self):
        self.assertEqual(self.switch("next", "--apply")[0], 0)
        (self.state / "llm-night.service").write_text("active")
        code, out = self.switch("--rollback", str(self.only_backup()))
        self.assertEqual(code, 1)
        self.assertEqual(self.active(), "next")


class Mode(SwitchTest):
    """bin/arbiter-mode with the real switch, a fake systemctl and a fake systemd-run."""

    def setUp(self):
        super().setUp()
        run = self.t / "systemd-run"
        run.write_text('#!/bin/sh\necho "$@" >> "$FAKE_STATE/systemd-run.log"\n')
        run.chmod(0o755)
        self.env["ARBITER_SYSTEMD_RUN"] = str(run)
        self.env["ARBITER_REVERT_UNIT"] = "arbiter-heavy-revert"
        self.env["ARBITER_WAIT_IDLE"] = "0"
        (self.root / "profile.normal").write_text("good\n")

    def mode(self, *args):
        done = subprocess.run([str(REPO / "bin/arbiter-mode"), *args], env=self.env, capture_output=True, text=True, timeout=120)
        return done.returncode, done.stdout + done.stderr

    def test_heavy_without_apply_is_a_dry_run(self):
        code, out = self.mode("heavy", "--for", "2h")
        self.assertEqual(code, 0, out)
        self.assertIn("target profile:  heavy-one", out)
        self.assertEqual(self.active(), "good")
        self.assertEqual(self.calls(), [])
        self.assertFalse((self.state / "systemd-run.log").exists())

    def test_heavy_then_normal_goes_there_and_back_and_a_timer_ends_heavy_mode(self):
        code, out = self.mode("heavy", "--apply", "--for", "2h")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.active(), "heavy-one")
        self.assertIn("--on-active=2h", (self.state / "systemd-run.log").read_text())
        self.assertIn("arbiter-mode normal --apply", (self.state / "systemd-run.log").read_text())
        code, out = self.mode("normal", "--apply")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.active(), "good")
        self.assertIn("stop arbiter-heavy-revert*.timer", "\n".join(self.calls()))

    def test_s7_a_refused_revert_says_so_and_arms_a_retry(self):
        notify = self.t / "bin"
        notify.mkdir()
        (notify / "notify-send").write_text('#!/bin/sh\necho "$@" >> "$FAKE_STATE/notify.log"\n')
        (notify / "notify-send").chmod(0o755)
        self.env["PATH"] = f"{notify}:{os.environ['PATH']}"
        self.assertEqual(self.mode("heavy", "--apply")[0], 0)
        self.world.busy = 1
        code, out = self.mode("normal", "--apply", "--revert")
        self.assertNotEqual(code, 0, out)
        self.assertEqual(self.active(), "heavy-one")
        self.assertIn("heavy mode did not end", (self.state / "notify.log").read_text())
        log = (self.state / "systemd-run.log").read_text()
        self.assertIn("--on-active=15min", log)
        self.assertIn("arbiter-heavy-revert-retry-", log)
        self.assertIn("normal --apply --revert", log)

    def test_s7_arming_the_timer_clears_a_failed_revert_service_first(self):
        self.assertEqual(self.mode("heavy", "--apply", "--for", "2h")[0], 0)
        self.assertIn("reset-failed arbiter-heavy-revert*", "\n".join(self.calls()))

    def test_a_failed_heavy_switch_sets_no_timer(self):
        self.world.bad.add("heavy-one")
        code, out = self.mode("heavy", "--apply", "--for", "2h")
        self.assertEqual(code, 3, out)
        self.assertFalse((self.state / "systemd-run.log").exists())
        self.assertEqual(self.active(), "good")


if __name__ == "__main__":
    unittest.main()
