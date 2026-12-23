from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path
from time import perf_counter
from typing import Literal
import hashlib

import numpy as np
from joblib import Parallel, delayed, dump, load
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from balif import BADIForest, active_learning, odds_datasets

  
FeedbackMode = Literal["individual", "mean", "unit"]    # individual: each observation receive its confidence 
                                                        # mean: each observation receive the expert average accuracy
                                                        # unit: each observationr receive confidence 1 (hard labels)

DEFAULT_FEEDBACK_MODES: list[FeedbackMode] = ["individual", "mean", "unit"]
DEFAULT_EXPERT_ACCURACIES = [1.0, 0.9, 0.75, 0.6]

DEFAULT_BATCH_SIZES = [1, 5, 10]
SUPPORTED_STRATEGIES = [
    "random",
    "independent_bald",
    "worstcase_bald",
    "independent_margin",
    "worstcase_margin",
    "batchbald",
]
DEFAULT_STRATEGIES =  SUPPORTED_STRATEGIES.copy()
DEFAULT_LABEL_BUDGET_FRACTION = 1.0 
FEEDBACK_CACHE_VERSION = 1
FEEDBACK_REPETITIONS: int | None = None                 # number of times we can query the same observation


# ======================== EXPERT SIMULATION ===============================================
def simulate_expert_feedback( 
    y_true: np.ndarray,             # true label 
    expert_accuracy: float,         # probability of the expert to give the correct label
    rng: np.random.Generator,       # random generator to sample the feedback
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Return
        - expert labels 
        - individual confidences 
        - mean confidence 
        - λ confidence parametr for modeling expert. 
    """
    if not 0.5 < expert_accuracy <= 1.0: raise ValueError("expert_accuracy must be in (0.5, 1]")
    
    p = expert_accuracy
    confidence_lambda = 2.0 * np.log(p / (1.0 - p)) if p < 1.0 else np.inf

    if p == 1.0: 
        # The expert is a perfect oracle (base BALIF/Batch-Balif setting)
        labels = y_true.copy()
        individual_confidences = np.ones(len(y_true), dtype=float)
        return labels, individual_confidences, 1.0, confidence_lambda
    
    u = rng.random(len(y_true))
    # 1 + 2/λ * log(1 - u * (1 - exp(-λ)))
    signed_confidences = 1.0 + 2.0 / confidence_lambda * np.log1p(-u * (-np.expm1(-confidence_lambda)))
    
    labels = np.where(signed_confidences > 0.0, y_true, 1 - y_true)
    individual_confidences = np.abs(signed_confidences)
    expected_confidence = (
        (1.0 - 2.0 / confidence_lambda)
        - (1.0 + 2.0 / confidence_lambda) * np.exp(-confidence_lambda)
        + (4.0 / confidence_lambda) * np.exp(-confidence_lambda / 2.0)
    ) / (1.0 - np.exp(-confidence_lambda))

    return (
        labels, 
        individual_confidences, 
        float(expected_confidence),
        confidence_lambda
    )


def expert_feedback_path(dataset: str, seed: int, expert_accuracy: float) -> Path:
    accuracy = f"{expert_accuracy:g}"
    return (
        Path(__file__).resolve().parent
        / ".feedback_cache"
        / f"v{FEEDBACK_CACHE_VERSION}"
        / dataset
        / f"expert_accuracy={accuracy}"
        / f"seed_{seed}.npz"
    )

def prepare_expert_feedback(
    dataset: str, 
    seed: int, 
    y_train: np.ndarray,
    expert_accuracy: float,
    draws: int = 1,
) -> tuple[np.ndarray, np.ndarray, float, float, str]: 
    """
    Cache responses in repetition-major order so every strategy sees the same draws.
    """

    # See if the dataset with that seed is already stored, if so load it and return that one.
    cache_path = expert_feedback_path(dataset, seed, expert_accuracy)
    if draws > 1:
        cache_path = cache_path.parent / f"draws={draws}" / cache_path.name
    y_train_sha256 = hashlib.sha256(np.ascontiguousarray(y_train).tobytes()).hexdigest()
    if cache_path.exists():
        with np.load(cache_path) as cached:
            if cached["y_train_sha256"].item() == y_train_sha256:
                return (
                    cached["labels"].copy(),
                    cached["individual_confidences"].copy(),
                    float(cached["expected_confidence"]),
                    float(cached["confidence_lambda"]),
                    cached["noisy_labels_sha256"].item(),
                )

    # Otherwise, create it
    feedback_rng = np.random.default_rng(np.random.SeedSequence([seed, 0]))
    labels, individual_confidences, expected_confidence, confidence_lambda = (
        simulate_expert_feedback(
            # Draw the first response for all points before drawing the next.
            # The first response is identical to the fixed-feedback experiment.
            np.tile(y_train, draws) if draws > 1 else y_train,
            expert_accuracy,
            feedback_rng,
        )
    )
    
    noisy_labels_sha256 = hashlib.sha256(np.ascontiguousarray(labels).tobytes()).hexdigest()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        labels=labels,
        individual_confidences=individual_confidences,
        expected_confidence=expected_confidence,
        confidence_lambda=confidence_lambda,
        noisy_labels_sha256=noisy_labels_sha256,
        y_train_sha256=y_train_sha256,
    )
    return (
        labels,                         # flattened (draws, n_samples)
        individual_confidences,         # flattened (draws, n_samples)
        expected_confidence,            # scalar, expected confidence of the expert
        confidence_lambda,              # scalar, confidence parameter λ used in the feedback distribution
        noisy_labels_sha256,            # sha256 hash of the noisy labels, used to check if the cached feedback is still valid
    )


# ======================== ACTIVE LEARNING ===============================================
def select_queries(
    model: BADIForest, 
    X: np.ndarray, 
    regions: np.ndarray,
    strategy: str,
    batch_size: int, 
    multiplicities: np.ndarray, 
    rng: np.random.Generator,
) -> np.ndarray: 
    
    mask = multiplicities > 0

    if strategy.startswith("independent"):
        _, interest_method = strategy.split("_", maxsplit=1)
        return active_learning.get_queries_independent(
            model=model,
            X=X,
            interest_method=interest_method,
            batch_size=batch_size,
            mask=mask,
            regions=regions,
            multiplicities=multiplicities,
        )
    
    if strategy.startswith("worstcase"):
        _, interest_method = strategy.split("_", maxsplit=1)
        return active_learning.get_queries_worstcase(
            model=model,
            X=X,
            interest_method=interest_method,
            batch_size=batch_size,
            mask=mask,
            regions=regions,
            multiplicities=multiplicities,
        )

    if strategy == "batchbald":
        return active_learning.get_queries_batchbald(
            model=model,
            X=X,
            batch_size=batch_size,
            mask=mask,
            regions=regions,
            multiplicities=multiplicities,
        )

    if strategy == "random":
        candidates = np.repeat(np.arange(len(X)), multiplicities)
        return rng.choice(candidates, size=batch_size, replace=False)

    raise ValueError(f"Unknown strategy: {strategy}")


# ======================== HELPER FUNCTIONS ===============================================
def decision_function_from_regions(model: BADIForest, regions: np.ndarray) -> np.ndarray:
    beliefs = model.gather_beliefs(regions)
    return model.aggregate_beliefs(beliefs).mu()


def get_feedback_repetitions(batch_size: int, feedback_repetitions: int | None = None) -> int:
    if feedback_repetitions is None:
        feedback_repetitions = FEEDBACK_REPETITIONS
    if feedback_repetitions is None:
        feedback_repetitions = batch_size
    if feedback_repetitions < 1:
        raise ValueError("feedback repetitions must be positive")
    return feedback_repetitions


def result_directory( 
    dataset: str, 
    batch_size: int, 
    expert_accuracy: float, 
    feedback_mode: FeedbackMode,
    strategy: str, 
    feedback_repetitions: int,
    label_budget_fraction: float,
    resample_feedback: bool = False,
) -> Path:
    budget = f"{label_budget_fraction:g}"
    accuracy = f"{expert_accuracy:g}"
    return (
        Path(__file__).resolve().parent
        / ("results_resampled" if resample_feedback else "results")
        / dataset
        / f"feedback_repetitions={feedback_repetitions}_budget={budget}"
        / f"batch_size={batch_size}_expert_accuracy={accuracy}"
        / f"feedback={feedback_mode}_strategy={strategy}"
    )

def initial_state_paths(dataset: str,seed: int) -> tuple[Path, Path]: 
    cache_dir = (
        Path(__file__).resolve().parent
        / ".model_cache"
        / dataset
        / "unique_training_data"
    )
    return cache_dir / f"seed_{seed}.joblib", cache_dir / f"seed_{seed}.npz"

def prepare_initial_state(dataset: str,  seed: int) -> tuple[Path, Path]: 

    # If the model and datasets are already cached, load and return them.
    model_path, data_path = initial_state_paths(dataset, seed)
    if model_path.exists() and data_path.exists():
        return model_path, data_path

    # Otherwise, load dataset, train-test split and initialize model.
    X, y = odds_datasets.load(dataset)
    contamination = y.mean()
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.5,random_state=seed,stratify=y)
    model = BADIForest(contamination=contamination,random_state=seed).fit(X_train)

    # in this way, you find the leaves just once for each sample.
    train_regions = model.estimators_apply(X_train)
    test_regions = model.estimators_apply(X_test)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    dump(model, model_path)
    np.savez_compressed(
        data_path,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        train_regions=train_regions,
        test_regions=test_regions,
    )
    return model_path, data_path


# ======================== MAIN LOOP/EXPERIMENT ===============================================
def run_sim(
    dataset: str, 
    batch_size: int, 
    strategy: str, 
    expert_accuracy: float,
    feedback_mode: FeedbackMode,
    seed: int, 
    label_budget_fraction: float = DEFAULT_LABEL_BUDGET_FRACTION,
    feedback_repetitions: int | None = None,
    timing_only: bool = False,
    resample_feedback: bool = False,
) -> Path | list[dict[str, str | int | float]]:
    
    if batch_size < 1: raise ValueError("batch_size must be >= 1")
    if not 0.0 <label_budget_fraction <= 1.0: raise ValueError("label_budget_fraction must be in (0, 1]")

    feedback_repetitions = get_feedback_repetitions(batch_size, feedback_repetitions)

    # the randomness in the query is separated from the randomness in the feedback generation
    query_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))

    # get initialized model and data
    model_path, data_path = prepare_initial_state(dataset, seed)
    model = load(model_path)
    with np.load(data_path) as initial_data: 
        X_train = initial_data["X_train"].copy()
        y_train = initial_data["y_train"].copy()
        y_test = initial_data["y_test"].copy()
        train_regions = initial_data["train_regions"].copy()
        test_regions = initial_data["test_regions"].copy()

    
    feedback_pool_size = len(X_train) * feedback_repetitions

    draws = feedback_repetitions if resample_feedback else 1
    y_train_observed, individual_confidences, expected_confidence, confidence_lambda, noisy_labels_sha256= prepare_expert_feedback(
        dataset,
        seed,
        y_train,
        expert_accuracy,
        draws=draws,
    )
    y_train_observed = y_train_observed.reshape(draws, len(y_train))
    individual_confidences = individual_confidences.reshape(draws, len(y_train))

    if feedback_mode == "individual":
        confidences = individual_confidences
    elif feedback_mode == "mean":
        confidences = np.full(
            individual_confidences.shape, 
            expected_confidence,
            dtype=float
        )
    elif feedback_mode == "unit":
        confidences = np.ones_like(individual_confidences, dtype=float)
    else: 
        raise ValueError(f"Unknown feedback_mode: {feedback_mode}")
    
    avp_test = [average_precision_score(y_test,decision_function_from_regions(model, test_regions),)]
    labels_queried = [0]
    label_budget = int(np.floor(feedback_pool_size * label_budget_fraction))
    remaining_feedback = np.full(len(X_train), feedback_repetitions, dtype=int)
    call_timings: list[dict[str, str | int | float]] = []
    call_index = 0

    while labels_queried[-1] < label_budget:
        current_batch_size = min(batch_size, label_budget - labels_queried[-1])
        if timing_only:
            selection_started = perf_counter()
            queries_before_call = labels_queried[-1]

        # choose the points to query
        idxs = select_queries(
            model,
            X_train,
            train_regions,
            strategy,
            current_batch_size,
            remaining_feedback,
            query_rng,
        )

        if timing_only:
            call_timings.append({
                "dataset": dataset,
                "d": feedback_repetitions,
                "batch_size": batch_size,
                "strategy": strategy,
                "seed": seed,
                "expert_accuracy": expert_accuracy,
                "feedback_mode": feedback_mode,
                "budget": label_budget_fraction,
                "call_index": call_index,
                "queries_before_call": queries_before_call,
                "queries_in_call": len(idxs),
                "resample_feedback": resample_feedback,
                "seconds": perf_counter() - selection_started,
            })
            call_index += 1

        # get corresponding label/confidence
        selected_labels = np.empty(len(idxs), dtype=y_train_observed.dtype)
        selected_confidences = np.empty(len(idxs), dtype=confidences.dtype)
        for position, sample_idx in enumerate(idxs): 
            if remaining_feedback[sample_idx] <= 0:
                raise RuntimeError(
                    f"Sample {sample_idx} was queried more than "
                    f"{feedback_repetitions} times"
                )
            # Consume each occurrence separately, including duplicates in one batch.
            draw = feedback_repetitions - remaining_feedback[sample_idx] if resample_feedback else 0
            selected_labels[position] = y_train_observed[draw, sample_idx]
            selected_confidences[position] = confidences[draw, sample_idx]
            remaining_feedback[sample_idx] -= 1

        # Update the model
        model.update(X_train[idxs, :],selected_labels,confidence=selected_confidences)

        # save queries 
        labels_queried.append(labels_queried[-1] + len(idxs))

        # re-evaluate model after update
        avp_test.append(average_precision_score(y_test, decision_function_from_regions(model, test_regions)))

    if label_budget_fraction == 1.0 and np.any(remaining_feedback):
        raise RuntimeError("Not all available expert feedback was queried")

    if timing_only:
        return call_timings

    save_dir = result_directory(
        dataset,
        batch_size,
        expert_accuracy,
        feedback_mode,
        strategy,
        feedback_repetitions,
        label_budget_fraction,
        resample_feedback=resample_feedback,
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    seed_path = save_dir / f"seed_{seed}.npz"
    np.savez_compressed(
        seed_path,
        avp_test=np.asarray(avp_test),
        labels_queried=np.asarray(labels_queried),
        seed=seed,
        expert_accuracy=expert_accuracy,
        feedback_mode=feedback_mode,
        noisy_labels_sha256=noisy_labels_sha256,
        confidence_lambda=confidence_lambda,
        feedback_repetitions=feedback_repetitions,
        resample_feedback=resample_feedback,
        label_budget_fraction=label_budget_fraction,
    )
    return seed_path

def aggregate_results(save_dir: Path, seeds: list[int]) -> Path:
    seed_files = [save_dir / f"seed_{seed}.npz" for seed in seeds]
    simulations = [np.load(path) for path in seed_files]

    try:
        labels_queried = simulations[0]["labels_queried"]
        if not all(
            np.array_equal(simulation["labels_queried"], labels_queried)
            for simulation in simulations
        ):
            raise ValueError(f"Mismatched labelling budgets in {save_dir}")

        aggregate_path = Path(f"{save_dir}.npz")
        np.savez_compressed(
            aggregate_path,
            avp_test=np.stack(
                [simulation["avp_test"] for simulation in simulations],
                axis=-1,
            ),
            labels_queried=labels_queried,
            noisy_labels_sha256=np.asarray(
                [
                    simulation["noisy_labels_sha256"].item()
                    for simulation in simulations
                ]
            ),
            seeds=np.asarray(seeds),
            resample_feedback=bool(simulations[0].get("resample_feedback", False)),
        )
        return aggregate_path
    finally:
        for simulation in simulations:
            simulation.close()


def aggregate_is_complete(aggregate_path: Path, seeds: list[int]) -> bool:
    if not aggregate_path.exists():
        return False
    with np.load(aggregate_path) as aggregate:
        return np.array_equal(aggregate["seeds"], np.asarray(seeds))

def copy_equivalent_batch_one_results(
    save_dir: Path,
    source_dir: Path,
    seeds: list[int],
) -> bool:
    """For batch size one, worst-case and independent selection coincide."""
    source_aggregate = Path(f"{source_dir}.npz")
    if not aggregate_is_complete(source_aggregate, seeds):
        return False

    save_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        shutil.copy2(source_dir / f"seed_{seed}.npz", save_dir / f"seed_{seed}.npz")
    shutil.copy2(source_aggregate, Path(f"{save_dir}.npz"))
    return True

def copy_equivalent_perfect_feedback_results(
    save_dir: Path,
    source_dir: Path,
    seeds: list[int],
) -> bool:
    """For a perfect expert, individual and mean confidence both equal one."""
    source_aggregate = Path(f"{source_dir}.npz")
    if not aggregate_is_complete(source_aggregate, seeds):
        return False

    save_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        source_seed = source_dir / f"seed_{seed}.npz"
        with np.load(source_seed) as source:
            payload = {key: source[key] for key in source.files}
        payload["feedback_mode"] = "mean"
        np.savez_compressed(save_dir / f"seed_{seed}.npz", **payload)

    shutil.copy2(source_aggregate, Path(f"{save_dir}.npz"))
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run BALIF experiments with the expert feedback model from the "
            "original simulation."
        )
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(odds_datasets.datasets_names),
        choices=odds_datasets.datasets_names,
    )
    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=int,
        default=DEFAULT_BATCH_SIZES,
    )
    parser.add_argument(
        "--expert-accuracies",
        nargs="+",
        type=float,
        default=DEFAULT_EXPERT_ACCURACIES,
    )
    parser.add_argument(
        "--feedback-modes",
        nargs="+",
        default=DEFAULT_FEEDBACK_MODES,
        choices=DEFAULT_FEEDBACK_MODES,
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=DEFAULT_STRATEGIES,
        choices=SUPPORTED_STRATEGIES,
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument(
        "--label-budget-fraction",
        type=float,
        default=DEFAULT_LABEL_BUDGET_FRACTION,
    )
    parser.add_argument(
        "--feedback-repetitions",
        type=int,
        default=None,
        help="Maximum feedback per sample; overrides FEEDBACK_REPETITIONS. "
             "If both are unset, uses the batch size.",
    )
    parser.add_argument(
        "--resample-feedback", action="store_true",
        help="Draw a fresh expert response per occurrence of a point. "
             "By default the first response is reused. Writes to results_resampled/.",
    )
    parser.add_argument("--n-jobs", type=int, default=10)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--overwrite", action="store_true")
    mode.add_argument("--timings-csv", type=Path,
                      help="Measure every requested selection and save only a new CSV. "
                           "Do not reuse or write experiment results.")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()

def main() -> None: 
    # args checks
    args = parse_args()
    if args.feedback_repetitions is not None and args.feedback_repetitions < 1:
        raise ValueError("feedback repetitions must be positive")
    timing_path = args.timings_csv.expanduser() if args.timings_csv is not None else None
    if timing_path is not None and timing_path.exists():
        raise FileExistsError(f"Timing output already exists: {timing_path}")
    invalid_accuracies = [
        accuracy
        for accuracy in args.expert_accuracies
        if not 0.5 < accuracy <= 1.0
    ]
    if invalid_accuracies:
        raise ValueError(
            "Expert accuracies must be in (0.5, 1]; invalid values: "
            f"{invalid_accuracies}"
        )

    combinations = [
        (dataset, batch_size, expert_accuracy, feedback_mode, strategy)
        for feedback_mode in args.feedback_modes
        for dataset in args.datasets
        for batch_size in args.batch_sizes
        for expert_accuracy in args.expert_accuracies
        for strategy in args.strategies
    ]

    if args.dry_run:
        return 

    
    timing_rows = []
    for dataset, batch_size, expert_accuracy, feedback_mode, strategy in tqdm(
        combinations,
        desc="Experiment configurations",
    ):
        feedback_repetitions = get_feedback_repetitions(batch_size, args.feedback_repetitions)
        simulation_args = {
            "dataset": dataset,
            "batch_size": batch_size,
            "strategy": strategy,
            "expert_accuracy": expert_accuracy,
            "feedback_mode": feedback_mode,
            "label_budget_fraction": args.label_budget_fraction,
            "feedback_repetitions": feedback_repetitions,
            "resample_feedback": args.resample_feedback,
        }

        # Always measure real calls, even when equivalent NPZ results exist.
        if timing_path is not None:
            per_seed_timings = Parallel(n_jobs=args.n_jobs)(
                delayed(run_sim)(seed=seed, timing_only=True, **simulation_args)
                for seed in args.seeds
            )
            timing_rows.extend(row for rows in per_seed_timings for row in rows)
            continue

        save_dir = result_directory(
            dataset,
            batch_size,
            expert_accuracy,
            feedback_mode,
            strategy,
            feedback_repetitions,
            args.label_budget_fraction,
            resample_feedback=args.resample_feedback,
        )
        aggregate_path = Path(f"{save_dir}.npz")

        if aggregate_is_complete(aggregate_path, args.seeds) and not args.overwrite:
            continue

        # if the expert is a perfect oracle, then all the using mean or confidence is exactly
        # the same so we can skip the mean (if not explicitly require to be overwritten)
        if (expert_accuracy == 1.0 and feedback_mode == "mean" and not args.overwrite):
            source_dir = result_directory(
                dataset,
                batch_size,
                expert_accuracy,
                "individual",
                strategy,
                feedback_repetitions,
                args.label_budget_fraction,
                resample_feedback=args.resample_feedback,
            )
            if copy_equivalent_perfect_feedback_results(save_dir,source_dir,args.seeds):
                continue

        # if batch is 1 point, then worst case and top-1 are the same. avoid worstcase, unless
        # explicitly required to be ovewritten
        if (batch_size == 1 and strategy.startswith("worstcase_") and not args.overwrite):
            _, interest_method = strategy.split("_", maxsplit=1)
            source_dir = result_directory(
                dataset,
                batch_size,
                expert_accuracy,
                feedback_mode,
                f"independent_{interest_method}",
                feedback_repetitions,
                args.label_budget_fraction,
                resample_feedback=args.resample_feedback,
            )
            if copy_equivalent_batch_one_results(save_dir, source_dir, args.seeds):
                continue

        # don't execute agains seeds that already completed unless explicitly required
        missing_seeds = [
            seed
            for seed in args.seeds
            if args.overwrite or not (save_dir / f"seed_{seed}.npz").exists()
        ]

        Parallel(n_jobs=args.n_jobs)(
            delayed(run_sim)(seed=seed, **simulation_args)
            for seed in missing_seeds
        )

        aggregate_results(save_dir, args.seeds)

    if timing_path is not None:
        timing_path.parent.mkdir(parents=True, exist_ok=True)
        fields = ("dataset", "d", "batch_size", "strategy", "seed", "expert_accuracy",
                  "feedback_mode", "budget", "call_index", "queries_before_call",
                  "queries_in_call", "seconds", "resample_feedback")
        with timing_path.open("x", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerows(timing_rows)


if __name__ == "__main__":
    main()
