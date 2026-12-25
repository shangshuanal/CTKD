"""Exercise the launcher and nnU-Net folder contracts on synthetic data, without training."""

import ast, json, os, sys, runpy, tempfile, contextlib, io, shutil
from pathlib import Path as P
from unittest.mock import patch
sys.path.insert(0, str(P(__file__).resolve().parents[1]))
from workflow import SEEDS, stage_source, workflow


def read(p):
    return p.read_text(encoding="utf-8-sig")


def check_workflows():
    with tempfile.TemporaryDirectory() as temp:
        for name in SEEDS:
            work = P(temp) / name
            stage_source(name, work, True)
            stage_source(name, work, False)
            with (
                contextlib.redirect_stdout(io.StringIO()),
                patch("subprocess.run") as calls,
            ):
                for stage in ("prepare", "train", "test"):
                    workflow(
                        name, stage, work, True, P(temp) / "example.zip"
                    ) if name != "KiTS19" or stage != "prepare" else workflow(
                        name, stage, work
                    )
                assert calls.called
                for call in calls.call_args_list:
                    cmd = call.args[0]
                    if cmd[0] == sys.executable:
                        assert (call.kwargs["cwd"] / cmd[2]).is_file(), cmd[2]
            print(name, "launcher OK")


def check_nnunet():
    root = P(__file__).resolve().parents[1] / "experiments"
    pc = root / "PTV/code"
    kc = root / "KiTS19/code"

    def put(p, j):
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_text(json.dumps(j), encoding="utf8")

    def mod(path):
        return runpy.run_path(str(path))

    def fake(cmd, env, **kw):
        f = int(cmd[3])
        t = cmd[5]
        k = "KITS_SEED" in env
        data = kcdata if k else pdata
        plan = cmd[7] if k else "nnUNetPlans"
        fold = (
            P(env["nnUNet_results"])
            / data
            / (t + "__" + plan + "__3d_fullres")
            / f"fold_{f}"
        )
        custom = P(env["nnUNet_extTrainer"])
        assert any(("class " + t + "(") in read(g) for g in custom.glob("*.py")), t
        if "NNUNET_TEACHER_CHECKPOINT" in env:
            assert P(env["NNUNET_TEACHER_CHECKPOINT"]).is_file()
        assert not fold.exists()
        prep = P(env["nnUNet_preprocessed"]) / data
        split = json.loads(read(prep / "splits_final.json"))[f]
        put(
            fold / "validation/summary.json",
            dict(
                metric_per_case=[
                    dict(reference_file=i + ".nii.gz") for i in split["val"]
                ],
                foreground_mean=dict(Dice=0.5),
                mean={"1": dict(Dice=0.4), "2": dict(Dice=0.6)},
            ),
        )
        put(
            fold / "debug.json",
            dict(
                batch_size=2,
                num_epochs=100,
                num_iterations_per_epoch=250,
                num_val_iterations_per_epoch=50,
                weight_decay=3e-5,
            )
            if not k
            else dict(
                batch_size=16,
                num_epochs=100,
                num_iterations_per_epoch=150,
                num_val_iterations_per_epoch=50,
            ),
        )
        for name in ["checkpoint_final.pth", "checkpoint_best.pth"]:
            (fold / name).touch()
        shutil.copyfile(prep / (plan + ".json"), fold.parent / "plans.json")
        jobs.append(fold)

    class Proc:
        def __init__(self, *a, **kw):
            fake(*a, **kw)
            self.stdout = []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def wait(self):
            return 0

    with tempfile.TemporaryDirectory() as tmp:
        b = P(tmp)
        jobs = []
        os.environ["PTV_BASE"] = tmp
        pdata = "Dataset501_PTV78"
        kcdata = "Dataset501_KiTS19"
        prep = b / "nnUNet_preprocessed" / pdata
        splits = [
            dict(
                train=[f"t{i}" for i in range(119)],
                val=[f"v{f}_{j}" for j in range(21)],
            )
            for f in range(3)
        ]
        put(prep / "splits_final.json", splits)
        put(prep / "dataset.json", {})
        shutil.copyfile(pc / "nnUNetPlans.json", prep / "nnUNetPlans.json")
        (b / "Scripts").mkdir()
        (b / "Scripts/nnUNetv2_train.exe").touch()
        run = mod(pc / "run_ptv_locked_seed.py")
        soft = mod(pc / "run_ptv_softconf_b2.py")
        bl = mod(pc / "run_ptv_baselines.py")
        ev = mod(pc / "ptv_test_eval.py")
        with (
            patch("shutil.which", return_value=str(b / "Scripts/nnUNetv2_train.exe")),
            patch("subprocess.run", fake),
            patch("subprocess.Popen", Proc),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            for seed in [2026, 42, 52]:
                run["run"](seed)
                for method in ("Teacher", "Student"):
                    for f in range(3):
                        assert ev["model_dir"](seed, method) / f"fold_{f}" in jobs
                soft["run"](seed, [0, 1, 2])
                with patch.object(sys, "argv", ["run", str(seed)]):
                    bl["main"]()
        assert len(jobs) == 72, len(jobs)
        print("PTV OK", len(jobs))
        jobs = []
        prep = b / "nnunet_preprocessed"
        (b / "nnunet_raw" / kcdata).mkdir(parents=True)
        put(b / "splits_seed_42/splits_final.json", splits)
        put(prep / kcdata / "splits_final.json", splits)
        for g in kc.glob("*.json"):
            shutil.copyfile(g, prep / kcdata / g.name)
        kit = mod(kc / "run_supervised_2024.py")
        with patch("subprocess.run", fake):
            kit["run"](b, prep, "fake")
        src = read(kc / "run_test_eval.py")
        ns = dict(
            os=os,
            BASE=b,
            OUTROOT=b / "test",
            DATASET=kcdata,
            PLAN_TEACHER=kit["SPECS"]["Teacher"][1],
            PLAN_STUDENT=kit["SPECS"]["Student"][1],
        )
        exec(src[src.index("TRAINERS =") : src.index("jobs = []")], ns)
        for f in range(3):
            for m in ("Teacher", "Student"):
                j = ns["make_job"]("s2024", m, f)
                assert (
                    j["source_checkpoint"].parent in jobs
                    and (j["trainer_dir"] / "nnUNetTrainer_DynUNet.py").exists()
                )
        assert len(jobs) == 6
        print("KiTS OK", len(jobs))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    check_workflows()
    check_nnunet()
