from dataclasses import dataclass, field, asdict
import json
from pathlib import Path
import shutil
from typing import List, Optional, Union
import torch


def resolve_use_gpu(preference: Union[bool, str] = "auto") -> bool:
    """Resolve whether GPU acceleration is genuinely available."""
    if preference is False:
        return False
    has_torch_cuda = bool(torch.cuda.is_available())
    has_nvidia = shutil.which("nvidia-smi") is not None
    if preference is True:
        if not (has_torch_cuda or has_nvidia):
            raise RuntimeError("GPU requested (use_gpu=True), but no CUDA device or nvidia-smi was found.")
        return True
    return has_torch_cuda and has_nvidia


@dataclass
class PipelineConfig:
    mode: str = "dev"
    datasets: List[str] = field(default_factory=lambda: ["ieee", "paysim", "ulb"])
    ieee_rows: Optional[int] = 50_000
    paysim_rows: Optional[int] = 400_000
    ulb_rows: Optional[int] = 150_000

    # Risk model training & tuning
    trees: int = 120
    cat_iters: int = 120
    es_rounds: int = 20
    n_tune: int = 2
    seeds: List[int] = field(default_factory=lambda: [42, 43])
    n_ens: int = 2
    cohort_n_ens: int = 2
    mlp_epochs: int = 5
    logreg_max_iter: int = 300

    # Novelty & uncertainty
    ae_epochs: int = 5
    svdd_epochs: int = 5
    ae_rows: int = 25_000
    if_rows: int = 25_000
    if_trees: int = 60
    mc_passes: int = 8

    # Evaluation, bootstrap, cohorts, drift, SHAP
    review_budgets: List[float] = field(default_factory=lambda: [0.005, 0.01, 0.02, 0.05])
    primary_budget: float = 0.01
    n_boot: int = 200
    run_cohorts: bool = True
    cohorts_per_def: int = 1
    cohort_min_support: int = 30
    cohort_min_test: int = 8
    run_delay_experiment: bool = True
    label_delays: List[Union[int, str]] = field(default_factory=lambda: [0, 1, 7, 14, "mixed"])
    refit_days: int = 3
    run_shap: bool = True
    shap_rows: int = 400
    shap_random_draws: int = 40
    drift_psi_threshold: float = 0.10

    # Hardware & paths
    use_gpu: Union[bool, str] = "auto"
    data_dir: str = "data/raw"
    output_dir: str = "results/dev"
    ieee_tx_path: Optional[str] = None
    ieee_id_path: Optional[str] = None
    paysim_path: Optional[str] = None
    ulb_path: Optional[str] = None

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_mode(cls, mode: str, **overrides) -> "PipelineConfig":
        if mode == "dev":
            cfg = cls(mode="dev", output_dir="results/dev")
        elif mode == "full":
            cfg = cls(
                mode="full",
                datasets=["ieee", "paysim", "ulb"],
                ieee_rows=None,
                paysim_rows=None,
                ulb_rows=None,
                trees=2000,
                cat_iters=1000,
                es_rounds=100,
                n_tune=3,
                seeds=[42, 43, 44],
                n_ens=5,
                cohort_n_ens=3,
                mlp_epochs=25,
                logreg_max_iter=500,
                ae_epochs=25,
                svdd_epochs=25,
                ae_rows=200_000,
                if_rows=200_000,
                if_trees=300,
                mc_passes=20,
                n_boot=1000,
                run_cohorts=True,
                cohorts_per_def=3,
                cohort_min_support=100,
                cohort_min_test=20,
                run_delay_experiment=True,
                refit_days=1,
                run_shap=True,
                shap_rows=3000,
                shap_random_draws=200,
                use_gpu="auto",
                output_dir="results/full",
            )
        else:
            raise ValueError(f"Unknown mode '{mode}'. Expected 'dev' or 'full'.")

        for k, v in overrides.items():
            if v is not None and hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg

    @classmethod
    def from_json(cls, path: Union[str, Path], **overrides) -> "PipelineConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**data)

    def resolve_paths(self, project_root: Path):
        data_root = project_root / self.data_dir
        ieee_tx = Path(self.ieee_tx_path) if self.ieee_tx_path else data_root / "ieee" / "train_transaction.csv"
        ieee_id = Path(self.ieee_id_path) if self.ieee_id_path else data_root / "ieee" / "train_identity.csv"
        paysim = Path(self.paysim_path) if self.paysim_path else data_root / "paysim" / "PS_20174392719_1491204439457_log.csv"
        ulb = Path(self.ulb_path) if self.ulb_path else data_root / "ulb" / "creditcard.csv"
        return {
            "ieee_tx": ieee_tx,
            "ieee_id": ieee_id,
            "paysim": paysim,
            "ulb": ulb,
        }
