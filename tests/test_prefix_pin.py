"""The front of a system prompt that sessions share, and the role-id guard.

A new OpenCode session sends the same long system prompt and tool list as the
one before it, and only the tail differs: a directory, a date. The router
keeps the shared front as an opening of its own, so such a session loads it
and reads the tail. These cases run a real Pool and the real Handler against
stub backends. Nothing loads a model.

Tokens are counted by the stub backend, which reports what each request read
and what its slot already held. "Re-evaluated" below is that `read` figure of
the router's read pass.
"""
import json
import sys
import unittest
import unittest.mock
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bin"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import router
import test_end_to_end as e2e
from fake_backend import CHARS_PER_TOKEN

# About 10k tokens of rules, one line each, the way a harness prompt reads.
FRONT = "".join(f"Rule {n}: keep the answer short and exact, line {n}.\n"
                for n in range(700))
TOOLS = [{"type": "function",
          "function": {"name": "read", "description": "D" * 2000,
                       "parameters": {"type": "object"}}}]


def system_of(directory="/work/a", date="Tue Dec 08 2026", front=FRONT):
    """A system prompt: the shared front, then the per-session env block."""
    return (front + "Here is some useful information about the environment:\n"
            f"<env>\n  Working directory: {directory}\n"
            f"  Is directory a git repo: yes\n  Today's date: {date}\n</env>\n")


FRONT_TOKENS = len(FRONT) // CHARS_PER_TOKEN


class PrefixPin(e2e.EndToEnd):
    """One stub backend with one slot, as prod has, and a tuning that fits
    the stub. The stub is recurrent: a slot reuses all of what it holds or
    none of it, as the hybrid model's does."""

    markers = ()
    slots = 1
    busy_ms = 20

    def setUp(self):
        super().setUp()
        e2e.SANDBOX.tuning = replace(e2e.SANDBOX.tuning,
                                     prefix_markers=self.markers)
        self.pool_ = self.pool([self.stub("cpu", 1, slots=self.slots,
                                          busy_ms=self.busy_ms,
                                          recurrent=True)])
        self.url = self.serve(self.pool_)

    def session(self, conv, system, text="fix the bug"):
        """One new session. Returns (evaluated, cached): the tokens the
        backend evaluated for it from first to last, builds of an opening
        included, and what its read pass found already in the slot."""
        before = self.cpu.counters["prompt_tokens_total"]
        self.turn(self.url, conv, text=text, system=system, tools=TOOLS)
        evaluated = self.cpu.counters["prompt_tokens_total"] - before
        return evaluated, self.cpu.probes[-1]["cached"]

    def fronts(self):
        """The saved fronts: file names of openings that name a front."""
        return [self.pool_.openings[k] for k in self.pool_.starts
                if k in self.pool_.openings]


class TheSecondSessionRestoresTheFront(PrefixPin):
    """No marker is configured: the router finds the front by comparing."""

    def test_a_cold_session_reads_everything(self):
        read, cached = self.session("a", system_of("/work/a"))
        self.assertGreater(read, FRONT_TOKENS)
        self.assertEqual(self.fronts(), [], "one session shows no front yet")

    def test_the_second_session_makes_the_front_and_the_third_loads_it(self):
        self.session("a", system_of("/work/a"))
        # The second differs from the first only in its directory. It reads
        # the front (it was going to read it anyway) and keeps a copy.
        read_b, cached_b = self.session("b", system_of("/work/b"))
        self.assertEqual(len(self.fronts()), 1, "no front was kept")
        name = self.fronts()[0]
        self.assertIn(name, self.cpu.saves)
        self.assertNotIn(name, self.cpu.restores)
        # It paid for the front once, as it would have anyway, and its read
        # pass then found the slot holding it: only the tail was left.
        self.assertGreater(read_b, FRONT_TOKENS)
        self.assertGreater(cached_b, FRONT_TOKENS - 20)

        read_c, cached_c = self.session("c", system_of("/work/c"))
        self.assertIn(name, self.cpu.restores, "the third did not load it")
        self.assertEqual(self.cpu.saves.count(name), 1, "the front was read again")
        # Restored from the pin: about the whole front is not re-evaluated.
        self.assertGreater(cached_c, FRONT_TOKENS - 20)
        self.assertLess(read_c, 120)
        # The first session's whole base and the front: nothing else.
        self.assertEqual(len([n for n in self.cpu.saves if n.startswith("base-")]), 2)

    def test_a_new_day_and_a_new_directory_still_reuse_it(self):
        self.session("a", system_of("/work/a", "Mon Dec 07 2026"))
        self.session("b", system_of("/work/b", "Mon Dec 07 2026"))
        name = self.fronts()[0]
        read, cached = self.session("tomorrow", system_of("/work/z", "Tue Dec 08 2026"))
        self.assertIn(name, self.cpu.restores)
        self.assertGreater(cached, FRONT_TOKENS - 20)
        self.assertLess(read, 120)
        # Same directory as the first, another date: the same front again.
        read, cached = self.session("again", system_of("/work/a", "Wed Dec 09 2026"))
        self.assertEqual(self.cpu.restores.count(name), 2)
        self.assertLess(read, 120)
        self.assertEqual(len(self.fronts()), 1, "a tail change made a new front")

    def test_the_same_whole_prompt_still_uses_the_ordinary_base(self):
        """The identical system prompt twice is the old case, which loads the
        base opening and builds no front."""
        self.session("a", system_of())
        self.session("b", system_of())
        self.assertEqual(self.fronts(), [])
        self.assertEqual(len(self.pool_.openings), 1)
        self.assertEqual(len(self.cpu.restores), 1)


class AChangedFrontFallsBack(PrefixPin):
    def setUp(self):
        super().setUp()
        self.session("a", system_of("/work/a"))
        self.session("b", system_of("/work/b"))
        self.old = self.fronts()[0]

    def test_a_change_deep_in_the_prompt_does_not_load_the_old_front(self):
        """A skill added in the middle: the old front no longer begins this
        prompt, so loading it would be a wasted restore and a full re-read."""
        edited = FRONT[:30000] + "A new rule that was added today.\n" + FRONT[30000:]
        before = len(self.cpu.restores)
        read, cached = self.session("c", system_of("/work/c", front=edited))
        self.assertEqual(self.cpu.restores[before:], [], "the old front was loaded")
        # It reads as much as the stale front could not give, no more: the
        # part before the edit is shared with the earlier sessions, so a
        # shorter front is made from it.
        self.assertGreater(cached, 7000)
        self.assertLess(cached, FRONT_TOKENS - 1000)
        self.assertEqual(len(self.fronts()), 2)

    def test_a_different_first_line_falls_back_to_a_whole_base(self):
        other = "You are another agent.\n" + FRONT[24:]
        before = len(self.cpu.restores)
        read, cached = self.session("c", system_of(front=other))
        self.assertEqual(self.cpu.restores[before:], [])
        self.assertGreater(read, FRONT_TOKENS)
        self.assertEqual(len(self.fronts()), 1, "no new front: nothing is shared")
        self.assertEqual(len(self.pool_.openings), 3)     # base a, front, base c


class AStaleFrontIsDropped(PrefixPin):
    def setUp(self):
        super().setUp()
        self.session("a", system_of("/work/a"))
        self.session("b", system_of("/work/b"))
        self.old = self.fronts()[0]

    def test_a_backend_that_refuses_the_file_loses_it_from_the_maps(self):
        self.cpu.fail_restore = True
        read, cached = self.session("c", system_of("/work/c"))
        self.assertEqual(self.fronts(), [])
        self.assertNotIn(self.old, self.pool_.openings.values())
        self.assertFalse((e2e.SANDBOX.store.slots / self.old).exists())
        self.assertEqual(cached, 0)
        self.assertGreater(read, FRONT_TOKENS, "the turn must read it all itself")

    def test_the_next_session_makes_the_front_again(self):
        self.cpu.fail_restore = True
        self.session("c", system_of("/work/c"))
        self.cpu.fail_restore = False
        read, cached = self.session("d", system_of("/work/d"))
        self.assertEqual(len(self.fronts()), 1)
        self.assertGreater(cached, FRONT_TOKENS - 20)
        self.assertGreater(read, FRONT_TOKENS, "d pays for the new front once")
        read, cached = self.session("e", system_of("/work/e"))
        self.assertIn(self.fronts()[0], self.cpu.restores)
        self.assertLess(read, 120)

    def test_only_the_newest_fronts_of_one_tool_list_are_kept(self):
        """Edit the prompt early each time and the old fronts pile up. Past
        prefix_keep the oldest goes, files and all."""
        self.pool_.tuning = replace(self.pool_.tuning, prefix_keep=2)
        made = [self.old]
        for n in range(3):
            edited = FRONT[:30000] + f"Edit {n}.\n" + FRONT[30000:]
            self.session(f"x{n}a", system_of("/work/a", front=edited))
            self.session(f"x{n}b", system_of("/work/b", front=edited))
            made += [f for f in self.fronts() if f not in made]
        left = self.fronts()
        self.assertEqual(len(left), 2, left)
        self.assertIn(made[-1], left)
        for gone in made[:-2]:
            self.assertNotIn(gone, left)
            self.assertFalse((e2e.SANDBOX.store.slots / gone).exists(), gone)

    def test_s11_a_front_that_is_being_loaded_is_not_swept_away(self):
        """Request A plans `load K1`; request B finishes a newer front under the same
        anchor. The sweep must leave K1's file for A's restore (review S11)."""
        self.pool_.tuning = replace(self.pool_.tuning, prefix_keep=2)
        for n in range(2):
            edited = FRONT[:30000] + f"Edit {n}.\n" + FRONT[30000:]
            self.session(f"y{n}a", system_of("/work/a", front=edited))
            self.session(f"y{n}b", system_of("/work/b", front=edited))
        self.assertEqual(self.pool_.loading, {})          # every load has ended and said so
        pool = self.pool_
        keys = [k for k in pool.openings if k in pool.starts]
        self.assertGreaterEqual(len(keys), 2)
        oldest, newest = keys[0], keys[-1]
        anchor = pool.starts[oldest][0]
        pool.tuning = replace(pool.tuning, prefix_keep=1)
        with pool.cv:
            self.assertEqual(pool._stale_fronts(anchor, {newest, oldest}), [])
            self.assertIn(oldest, pool.openings)
            dropped = pool._stale_fronts(anchor, {newest})
        self.assertIn(oldest, [k for k in keys if k not in pool.openings])
        self.assertEqual(len(dropped), len(keys) - 1)

    def test_a_front_survives_a_restart_and_a_missing_file_does_not(self):
        self.pool_.save_openings()
        again = self.pool([self.stub("cpu2", 2, slots=2)])
        again.adopt()
        self.assertEqual(sorted(again.starts), sorted(self.pool_.starts))
        # Lose the file: the next adoption forgets the front.
        (e2e.SANDBOX.store.slots / self.old).unlink()
        (e2e.SANDBOX.store.blocks / self.old).unlink(missing_ok=True)
        third = self.pool([self.stub("cpu3", 3, slots=2)])
        third.adopt()
        self.assertEqual(third.starts, {})


class AMarkerNamesTheTailAtOnce(PrefixPin):
    markers = ("<env>", "Today's date:")

    def test_the_first_session_makes_the_front_and_the_second_loads_it(self):
        read, cached = self.session("a", system_of("/work/a"))
        self.assertEqual(len(self.fronts()), 1)
        name = self.fronts()[0]
        self.assertGreater(cached, FRONT_TOKENS - 20, "the tail was not read alone")
        read_b, cached_b = self.session("b", system_of("/work/b", "Wed Dec 09 2026"))
        self.assertIn(name, self.cpu.restores)
        self.assertLess(read_b, 120)
        self.assertEqual(len(self.fronts()), 1)

    def test_the_earliest_marker_ends_the_front(self):
        """`Today's date:` comes after the directory line, so a cut there
        would put the directory in the front and no other directory would
        match."""
        text = system_of("/work/a")
        cut = router.marker_cut(text, self.markers, 2000)
        self.assertEqual(text[cut:cut + 5], "<env>")
        self.assertEqual(text[cut - 1], "\n")



class SessionsThatStartTogetherShareOneFront(PrefixPin):
    """The stampede, for a front: four sessions that differ in their tail,
    and nobody has the front yet. One reads and saves it, the rest wait."""

    markers = ("<env>",)
    slots = 4
    busy_ms = e2e.READ_MS

    def test_the_front_is_read_once_for_all_of_them(self):
        boxes = [self.start_turn(self.url, f"s{n}", system=system_of(f"/work/{n}"),
                                 tools=TOOLS) for n in range(4)]
        self.assertTrue(e2e.wait_for(lambda: all("reply" in b or "error" in b
                                                 for b in boxes), patience=30))
        self.assertEqual([b for b in boxes if "error" in b], [])
        self.assertEqual(len(self.fronts()), 1)
        name = self.fronts()[0]
        self.assertEqual(self.cpu.saves.count(name), 1,
                         "the front was read more than once")
        self.assertGreaterEqual(self.cpu.restores.count(name), 1)
        self.assertEqual([n for n in self.cpu.saves if n.startswith("base-")],
                         [name], "a whole base was built beside the front")


class AnAnthropicClientKeepsItsSystemPromptInAField(e2e.EndToEnd):
    """Claude Code sends /v1/messages, with `system` apart from the messages."""

    def post(self, url, conv, system):
        body = json.dumps({"model": "fake-model", "max_tokens": 16,
                           "system": system, "tools": TOOLS,
                           "messages": [{"role": "user", "content": "hi"}]}).encode()
        request = urllib.request.Request(
            url + "/v1/messages", data=body, method="POST",
            headers={"Content-Type": "application/json",
                     "x-claude-code-session-id": conv})
        with urllib.request.urlopen(request, timeout=30) as reply:
            reply.read()

    def test_the_front_is_made_and_loaded(self):
        pool = self.pool([self.stub("cpu", 1, slots=1, recurrent=True)])
        url = self.serve(pool)
        self.post(url, "a", system_of("/work/a"))
        self.post(url, "b", system_of("/work/b"))
        fronts = [pool.openings[k] for k in pool.starts if k in pool.openings]
        self.assertEqual(len(fronts), 1)
        self.post(url, "c", system_of("/work/c", "Wed Dec 09 2026"))
        self.assertIn(fronts[0], self.cpu.restores)
        probe = self.cpu.probes[-1]
        self.assertLess(probe["read"], 120)
        self.assertGreater(probe["cached"], FRONT_TOKENS - 20)


class ARoleIdNoBackendAnswersTo(e2e.EndToEnd):
    """`heavy` asked while the normal model runs used to be answered by the
    normal model, and nobody knew."""

    def ask(self, url, model):
        body = json.dumps({"model": model, "messages": [
            {"role": "user", "content": "hello"}]}).encode()
        request = urllib.request.Request(
            url + "/v1/chat/completions", data=body, method="POST",
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=30) as reply:
                return reply.status, json.load(reply)
        except urllib.error.HTTPError as err:
            return err.code, json.load(err)

    def start(self, *aliases):
        spec = self.stub("cpu", 1, aliases=set(aliases) if aliases else None)
        pool = self.pool([spec])
        if aliases:
            self.assertTrue(e2e.wait_for(
                lambda: self.backend(pool, "cpu").get("aliases")),
                "the pool never read the aliases")
        return pool, self.serve(pool)

    def test_heavy_while_normal_runs_is_409_with_the_cure(self):
        pool, url = self.start("coder", "qwen4-35b-a3b")
        code, body = self.ask(url, "heavy")
        self.assertEqual(code, 409)
        self.assertIn("heavy mode is not active; run arbiter-mode heavy",
                      body["error"]["message"])
        self.assertIn("qwen4-35b-a3b", body["error"]["message"])
        self.assertEqual(self.cpu.chats, [], "the backend was asked anyway")

    def test_coder_while_heavy_runs_is_409_too(self):
        pool, url = self.start("heavy", "ornith-122b")
        code, body = self.ask(url, "coder")
        self.assertEqual(code, 409)
        self.assertIn("arbiter-mode normal", body["error"]["message"])

    def test_a_role_the_backend_lists_goes_through(self):
        pool, url = self.start("coder", "qwen4-35b-a3b")
        for model in ("coder", "qwen4-35b-a3b"):
            self.assertEqual(self.ask(url, model)[0], 200, model)

    def test_other_ids_are_forwarded_as_before(self):
        pool, url = self.start("coder", "qwen4-35b-a3b")
        for model in ("qwen3.8-27b-ablit", "gpt-5", "fake-model", ""):
            self.assertEqual(self.ask(url, model)[0], 200, model)

    def test_a_backend_that_does_not_list_names_judges_nothing(self):
        pool, url = self.start()           # /v1/models answers 404
        self.assertEqual(self.ask(url, "heavy")[0], 200)

    def test_it_follows_the_backend_when_the_mode_changes(self):
        pool, url = self.start("coder", "qwen4-35b-a3b")
        self.assertEqual(self.ask(url, "heavy")[0], 409)
        self.cpu.aliases = {"heavy", "ornith-122b"}
        self.cpu.model = "heavy"           # /props now names another model
        self.assertTrue(e2e.wait_for(
            lambda: "heavy" in (self.backend(pool, "cpu").get("aliases") or ())))
        self.assertEqual(self.ask(url, "heavy")[0], 200)
        self.assertEqual(self.ask(url, "coder")[0], 409)

    def test_the_role_list_is_a_setting(self):
        e2e.SANDBOX.tuning = replace(e2e.SANDBOX.tuning, role_ids=())
        pool, url = self.start("coder", "qwen4-35b-a3b")
        self.assertEqual(self.ask(url, "heavy")[0], 200)


class TheBodyHelpers(unittest.TestCase):
    def test_a_body_without_a_role_name_is_not_parsed(self):
        body = json.dumps({"model": "gpt", "messages": []}).encode()
        self.assertIsNone(router.asked_model(body, ("heavy",)))

    def test_a_body_that_only_holds_encoder_or_decoder_is_not_parsed(self):
        body = json.dumps({"model": "gpt", "messages": [{"role": "user", "content": "the encoder and the decoder"}]}).encode()
        self.assertIsNone(router.asked_model(body, ("coder",)))
        with unittest.mock.patch("json.loads", side_effect=AssertionError("parsed")):
            self.assertIsNone(router.asked_model(body, ("coder",)))

    def test_the_model_field_decides_not_a_mention_in_the_text(self):
        body = json.dumps({"model": "qwen",
                           "messages": [{"role": "user",
                                         "content": "heavy"}]}).encode()
        self.assertIsNone(router.asked_model(body, ("heavy", "coder")))
        body = json.dumps({"model": "heavy", "messages": []}).encode()
        self.assertEqual(router.asked_model(body, ("heavy", "coder")), "heavy")

    def test_a_marker_that_is_not_found_gives_no_cut(self):
        self.assertIsNone(router.marker_cut(system_of(), ("<nothing>",), 2000))

    def test_a_marker_in_a_short_front_gives_no_cut(self):
        self.assertIsNone(router.marker_cut("a\n<env>\n" + "x" * 5000,
                                            ("<env>",), 2000))

    def test_the_last_place_of_a_marker_counts(self):
        text = "w" * 3000 + "\nsee <env> docs\n" + "x" * 3000 + "\n<env>\ntail\n"
        cut = router.marker_cut(text, ("<env>",), 2000)
        self.assertEqual(text[cut:], "<env>\ntail\n")

    def test_a_cut_never_lands_before_a_blank_line_or_an_indent(self):
        """The tokenizer joins a line break with the white space after it, so
        a front that ends there would not be the start of the prompt's own
        tokens, and a recurrent model cannot step back from that."""
        body = "a" * 3000 + "\nsecond line\n"
        for tail in ("\nblank before this\n", "  indented\n", "<env>\n"):
            text = body + tail
            cut = router.line_start(text, len(body) + (1 if tail[0] == "\n" else 0), 2000)
            self.assertEqual(text[cut - 1], "\n")
            self.assertFalse(text[cut].isspace(), repr(text[cut - 5:cut + 5]))

    def test_an_indented_marker_line_cuts_at_the_line_before(self):
        text = "a" * 3000 + "\nlast stable line\n  <env>\nx\n"
        cut = router.marker_cut(text, ("<env>",), 2000)
        self.assertEqual(text[cut:cut + 6], "last s")

    def test_the_shared_front_ignores_one_odd_prompt(self):
        base = "".join(f"line {n}\n" for n in range(1000))
        odd = base[:2500] + "another agent entirely\n" * 50
        mine = base + "dir /c\n"
        got = router.shared_front(mine, [odd, base + "dir /a\n", base + "dir /b\n"],
                                  2000)
        self.assertEqual(got, len(base))

    def test_the_shared_front_is_the_shortest_that_all_the_close_ones_share(self):
        base = "".join(f"line {n}\n" for n in range(1000))
        mine = base + "cwd /a\nday 3\n"
        got = router.shared_front(
            mine, [base + "cwd /a\nday 1\n", base + "cwd /b\nday 1\n"], 2000)
        self.assertEqual(got, len(base))

    def test_nothing_shared_or_the_same_prompt_gives_none(self):
        base = "".join(f"line {n}\n" for n in range(1000))
        self.assertIsNone(router.shared_front(base, [base], 2000))
        self.assertIsNone(router.shared_front(base, ["x" + base], 2000))
        self.assertIsNone(router.shared_front(base, [], 2000))

    def test_the_settings_come_from_the_environment(self):
        on = router.Tuning.from_env({"PREFIX_MARKERS": "<env>|Today",
                                     "PREFIX_KEEP": "6", "ROLE_IDS": "heavy"})
        self.assertEqual((on.prefix_markers, on.prefix_keep, on.role_ids),
                         (("<env>", "Today"), 6, ("heavy",)))
        self.assertTrue(on.prefix_pin)
        off = router.Tuning.from_env({"PREFIX_PIN": "0", "ROLE_IDS": ""})
        self.assertEqual((off.prefix_pin, off.role_ids), (False, ()))
        default = router.Tuning.from_env({})
        self.assertEqual((default.prefix_markers, default.role_ids),
                         ((), ("coder", "heavy")))

    def test_the_system_text_is_the_last_leading_system_message(self):
        messages = [{"role": "system", "content": "one"},
                    {"role": "system", "content": "two"},
                    {"role": "user", "content": "hi"}]
        self.assertEqual(router.system_source(messages, ""), (1, "two"))
        self.assertEqual(router.system_source(messages, "field"), (None, "field"))
        self.assertEqual(router.system_source(messages[2:], ""), (None, ""))

    def test_the_anchor_does_not_depend_on_the_text_but_on_the_tools(self):
        a = router.prefix_anchor(TOOLS, [], None, "/x")
        self.assertEqual(a, router.prefix_anchor(TOOLS, [], None, "/x"))
        self.assertNotEqual(a, router.prefix_anchor([], [], None, "/x"))
        self.assertNotEqual(a, router.prefix_anchor(TOOLS, [], {"k": 1}, "/x"))
        self.assertNotEqual(a, router.prefix_anchor(TOOLS, [], None, "/y"))


if __name__ == "__main__":
    unittest.main()
