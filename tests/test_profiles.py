"""Model profiles: profiles/NAME.sh, picked by bin/profile.sh, read by the launch scripts.

Each test builds the command line with LAUNCH_PRINT=1, which prints it and starts nothing,
so no model loads and no file has to exist.
"""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FIXTURE = REPO / "tests/fixtures/config.overdrive.sh"
HOME = "/h"


class Env:
    """A throwaway ROOT that shares the repo's bin/ and has its own profiles/ and profile.active."""

    def __init__(self, test, profiles=None):
        self.tmp = tempfile.TemporaryDirectory()
        test.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "bin").symlink_to(REPO / "bin")
        self.profiles = self.root / "profiles"
        self.profiles.mkdir()
        for name, text in (profiles or {}).items():
            (self.profiles / f"{name}.sh").write_text(text)

    def launch(self, script="qwen-mtp.sh", config=FIXTURE, **env):
        base = {"PATH": os.environ["PATH"], "HOME": HOME, "ROOT": str(self.root), "CONFIG_LOCAL": str(config),
                "ARBITER_PROFILES_DIR": str(self.profiles), "LAUNCH_PRINT": "1", "PORT": "8180"}
        base.update({k: v for k, v in env.items() if v is not None})
        done = subprocess.run(["bash", str(self.root / "bin" / script)], env=base, capture_output=True,
                              text=True, timeout=30)
        return done.returncode, done.stdout.split("\n")[:-1], done.stderr

    def words(self, **kw):
        code, out, err = self.launch(**kw)
        assert code == 0, err
        return out


def value_of(words, flag):
    return words[words.index(flag) + 1]


PROFILE = """PROFILE_DESC=test
PROFILE_READY=1
ALIAS=coder,model-a
MODEL_Q8=/w/a.gguf
DRAFT_MODE=file
DRAFT=/w/a-draft.gguf
DRAFT_TYPE=mtp
NGL=99
N_CPU_MOE=40
CTX=32768
KV_K=q8_0
KV_V=q8_0
"""


class Shipped(unittest.TestCase):
    """profiles/qwen4.sh must give the command line config.local.sh gave on 2026-12-08."""

    def test_qwen4_profile_is_the_legacy_config_and_both_carry_the_role_alias(self):
        env = Env(self)
        shipped = REPO / "profiles"
        legacy = env.words(ARBITER_PROFILES_DIR=str(shipped))
        qwen4 = env.words(ARBITER_PROFILES_DIR=str(shipped), ARBITER_PROFILE="qwen4")
        # Review B2: no profile (config.local.sh says ALIAS=qwen4-35b-a3b) gets the role alias too,
        # so a rollback of the first adoption, or a start before it, still answers to "coder".
        self.assertEqual(value_of(legacy, "--alias"), "coder,qwen4-35b-a3b")
        self.assertEqual(value_of(qwen4, "--alias"), "coder,qwen4-35b-a3b")
        # The profile drafts 2 tokens (night-1 bench 2026-12-09); the no-profile path keeps the default 3.
        self.assertEqual(value_of(qwen4, "--spec-draft-n-max"), "2")
        self.assertEqual(value_of(legacy, "--spec-draft-n-max"), "3")
        same = lambda words: [w for i, w in enumerate(words) if not (i and words[i - 1] == "--spec-draft-n-max")]
        self.assertEqual(same(qwen4), same(legacy))

    def test_qwen4_flags_are_the_prod_flags(self):
        env = Env(self)
        words = env.words(ARBITER_PROFILES_DIR=str(REPO / "profiles"), ARBITER_PROFILE="qwen4")
        self.assertEqual(value_of(words, "--n-cpu-moe"), "28")
        self.assertEqual(value_of(words, "--ctx-size"), "65536")
        self.assertEqual(value_of(words, "--model-draft"), f"{HOME}/models/qwen4/mtp-Qwen4-35B-A3B-Q8_0.gguf")
        self.assertEqual(value_of(words, "--spec-draft-n-max"), "2")
        self.assertIn("--cpu-moe-draft", words)
        self.assertNotIn("--cache-type-k", words)

    def test_bonsai27b_c65k_is_the_duel_server(self):
        """The flags of night job 34-duel-bonsai27b-c65k-s2 (its server.args), plus the arbiter's own."""
        env = Env(self)
        words = env.words(ARBITER_PROFILES_DIR=str(REPO / "profiles"), ARBITER_PROFILE="bonsai27b-c65k")
        self.assertEqual(value_of(words, "--alias"), "coder,ternary-bonsai-2.5-27b")
        self.assertEqual(value_of(words, "--model"), f"{HOME}/models/Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf")
        self.assertEqual(value_of(words, "--n-gpu-layers"), "99")
        self.assertEqual(value_of(words, "--ctx-size"), "65536")
        self.assertEqual(value_of(words, "--cache-type-k"), "q8_0")
        self.assertEqual(value_of(words, "--cache-type-v"), "q8_0")
        self.assertEqual(value_of(words, "--spec-type"), "draft-mtp")
        self.assertEqual(value_of(words, "--spec-draft-n-max"), "3")
        self.assertNotIn("--model-draft", words)      # the MTP head is in the model file
        self.assertNotIn("--n-cpu-moe", words)        # dense
        self.assertEqual(value_of(words, "--reasoning-budget"), "3000")
        self.assertEqual(value_of(words, "--reasoning-budget-message"), "Okay, I have enough. Now the answer.")
        self.assertEqual(value_of(words, "--reasoning-effort"), "medium")
        self.assertEqual(value_of(words, "-fit"), "off")
        self.assertEqual(words[len(words) - 1 - words[::-1].index("--flash-attn") + 1], "on")  # the last one wins
        for flag, value in (("--temp", "1.0"), ("--top-p", "0.95"), ("--top-k", "20"), ("--min-p", "0.0"),
                            ("--presence-penalty", "0.0")):
            self.assertEqual(value_of(words, flag), value, flag)

    def test_only_the_bonsai_profile_sets_a_reasoning_budget(self):
        env = Env(self)
        for path in sorted((REPO / "profiles").glob("*.sh")):
            words = env.words(ARBITER_PROFILES_DIR=str(REPO / "profiles"), ARBITER_PROFILE=path.stem)
            self.assertEqual("--reasoning-budget" in words, path.stem == "bonsai27b-c65k", path.name)

    def test_every_shipped_profile_loads_and_names_a_role_alias(self):
        env = Env(self)
        for path in sorted((REPO / "profiles").glob("*.sh")):
            words = env.words(ARBITER_PROFILES_DIR=str(REPO / "profiles"), ARBITER_PROFILE=path.stem)
            first = value_of(words, "--alias").split(",")[0]
            self.assertIn(first, ("coder", "heavy"), path.name)

    def test_the_heavy_profile_is_the_only_one_that_answers_to_heavy(self):
        env = Env(self)
        heavy = [p.stem for p in (REPO / "profiles").glob("*.sh")
                 if "heavy" in value_of(env.words(ARBITER_PROFILES_DIR=str(REPO / "profiles"),
                                                  ARBITER_PROFILE=p.stem), "--alias").split(",")]
        self.assertEqual(heavy, ["ornith-122b"])

    def test_a_profile_with_todo_values_will_not_serve(self):
        env = Env(self)
        shipped = str(REPO / "profiles")
        code, _, err = env.launch(ARBITER_PROFILES_DIR=shipped, ARBITER_PROFILE="ornith-122b", LAUNCH_PRINT="0",
                                  SERVER_MTP="/bin/true", MODEL_Q8="/bin/true")
        self.assertNotEqual(code, 0)
        self.assertIn("not ready", err)


class Choosing(unittest.TestCase):
    def test_no_profile_is_the_old_behaviour(self):
        env = Env(self, {"a": PROFILE})
        words = env.words()
        self.assertEqual(value_of(words, "--alias"), "coder,qwen4-35b-a3b")

    def test_no_profile_and_no_alias_at_all_still_gets_the_role_alias(self):
        env = Env(self)
        config = env.root / "config.sh"
        config.write_text("".join(l + "\n" for l in FIXTURE.read_text().splitlines() if "ALIAS" not in l))
        self.assertEqual(value_of(env.words(config=config), "--alias"), "coder,qwen3.8-flash-next-mtp")

    def test_an_alias_that_already_holds_a_role_is_left_alone(self):
        env = Env(self)
        for given in ("heavy,big", "x,coder"):
            config = env.root / "config.sh"
            config.write_text(FIXTURE.read_text() + f"\nexport ALIAS={given}\n")
            self.assertEqual(value_of(env.words(config=config), "--alias"), given)

    def test_profile_active_picks_the_profile_and_the_environment_beats_the_file(self):
        env = Env(self, {"a": PROFILE, "b": PROFILE.replace("model-a", "model-b")})
        (env.root / "profile.active").write_text("a\n")
        self.assertEqual(value_of(env.words(), "--alias"), "coder,model-a")
        self.assertEqual(value_of(env.words(ARBITER_PROFILE="b"), "--alias"), "coder,model-b")

    def test_config_local_can_name_the_profile_and_the_file_beats_it(self):
        env = Env(self, {"a": PROFILE, "b": PROFILE.replace("model-a", "model-b")})
        config = env.root / "config.sh"
        config.write_text(FIXTURE.read_text() + "\nexport ARBITER_PROFILE=a\n")
        self.assertEqual(value_of(env.words(config=config), "--alias"), "coder,model-a")
        (env.root / "profile.active").write_text("b\n")
        self.assertEqual(value_of(env.words(config=config), "--alias"), "coder,model-b")

    def test_unknown_and_unsafe_names_are_refused(self):
        env = Env(self, {"a": PROFILE})
        for name in ("nope", "../a", "a b"):
            code, _, err = env.launch(ARBITER_PROFILE=name)
            self.assertNotEqual(code, 0, name)
            self.assertRegex(err, "no profile|bad profile name")

    def test_the_profile_beats_a_stale_model_line_in_config_local(self):
        # the fixture still says N_CPU_MOE 28, CTX 65536, the qwen4 model and draft
        words = Env(self, {"a": PROFILE}).words(ARBITER_PROFILE="a")
        self.assertEqual(value_of(words, "--n-cpu-moe"), "40")
        self.assertEqual(value_of(words, "--ctx-size"), "32768")
        self.assertEqual(value_of(words, "--model"), "/w/a.gguf")
        self.assertEqual(value_of(words, "--model-draft"), "/w/a-draft.gguf")

    def test_a_name_the_profile_leaves_out_does_not_come_back_from_config_local(self):
        text = PROFILE.replace("N_CPU_MOE=40\n", "")
        words = Env(self, {"a": text}).words(ARBITER_PROFILE="a")
        self.assertEqual(value_of(words, "--n-cpu-moe"), "48")    # the launch script's own default

    def test_a_sweep_in_the_environment_beats_the_profile(self):
        words = Env(self, {"a": PROFILE}).words(ARBITER_PROFILE="a", N_CPU_MOE="24", CTX="16384")
        self.assertEqual(value_of(words, "--n-cpu-moe"), "24")
        self.assertEqual(value_of(words, "--ctx-size"), "16384")

    def test_a_profile_cannot_set_host_settings(self):
        words = Env(self, {"a": PROFILE + "THREADS=99\nNUMA_MODE=distribute\n"}).words(ARBITER_PROFILE="a")
        self.assertEqual(value_of(words, "--threads"), "6")


class Shapes(unittest.TestCase):
    def words(self, extra, **kw):
        return Env(self, {"a": PROFILE + extra}).words(ARBITER_PROFILE="a", **kw)

    def test_kv_types_become_flags_and_unset_ones_do_not(self):
        words = self.words("")
        self.assertEqual(value_of(words, "--cache-type-k"), "q8_0")
        self.assertEqual(value_of(words, "--cache-type-v"), "q8_0")
        words = Env(self, {"a": PROFILE.replace("KV_K=q8_0\nKV_V=q8_0\n", "")}).words(ARBITER_PROFILE="a")
        self.assertNotIn("--cache-type-k", words)

    def test_a_model_with_its_own_mtp_head_has_no_draft_file(self):
        words = self.words("DRAFT_MODE=self\nN_DRAFT_MAX=2\n")
        self.assertNotIn("--model-draft", words)
        self.assertNotIn("--cpu-moe-draft", words)
        self.assertEqual(value_of(words, "--spec-type"), "draft-mtp")
        self.assertEqual(value_of(words, "--spec-draft-n-max"), "2")

    def test_no_speculation(self):
        words = self.words("DRAFT_MODE=none\n")
        for flag in ("--model-draft", "--spec-type", "--spec-draft-n-max"):
            self.assertNotIn(flag, words)

    def test_a_dense_model_has_no_expert_flag(self):
        self.assertNotIn("--n-cpu-moe", self.words("N_CPU_MOE=none\n"))

    def test_extra_args_and_sampling_come_through(self):
        words = self.words("EXTRA_ARGS='--no-mmap --swa-full'\nSAMPLING_ARGS='--temp 0.6 --top-k 40'\n")
        self.assertIn("--no-mmap", words)
        self.assertIn("--swa-full", words)
        self.assertEqual(value_of(words, "--temp"), "0.6")
        self.assertNotIn("--top-p", words)

    def test_reasoning_budget_and_its_message_come_through_and_unset_ones_do_not(self):
        words = self.words("REASONING_BUDGET=1500\nREASONING_BUDGET_MESSAGE='Stop, answer now.'\n")
        self.assertEqual(value_of(words, "--reasoning-budget"), "1500")
        self.assertEqual(value_of(words, "--reasoning-budget-message"), "Stop, answer now.")
        words = self.words("")
        self.assertNotIn("--reasoning-budget", words)
        self.assertNotIn("--reasoning-budget-message", words)

    def test_a_budget_in_the_environment_beats_the_profile(self):
        words = self.words("REASONING_BUDGET=1500\n", REASONING_BUDGET="800")
        self.assertEqual(value_of(words, "--reasoning-budget"), "800")

    def test_bad_draft_mode_is_refused(self):
        code, _, err = Env(self, {"a": PROFILE + "DRAFT_MODE=eagle\n"}).launch(ARBITER_PROFILE="a")
        self.assertNotEqual(code, 0)
        self.assertIn("DRAFT_MODE must be file, self or none", err)

    def test_the_profile_alias_is_what_the_server_is_told(self):
        self.assertEqual(value_of(self.words("ALIAS=heavy,big\n"), "--alias"), "heavy,big")


if __name__ == "__main__":
    unittest.main()
