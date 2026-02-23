import os
import numpy as np
import matplotlib.pyplot as plt
from balif import odds_datasets

if __name__ == "__main__":
    file_dir = os.path.dirname(os.path.abspath(__file__))

    # compare worstcase and batchbald
    for batch_size in [10, 5, 1]:
        for expert_accuracy in [1.0, 0.9, 0.75, 0.6]:
            plt.figure(figsize=(10, 12))
            for i, dataset in enumerate(
                odds_datasets.small_datasets_names
                + odds_datasets.medium_datasets_names
                + odds_datasets.large_datasets_names
                + ["legend"]
            ):
                try:
                    plt.subplot(6, 3, i + 1)
                    for strategy, label, color, linestyle in [
                        ("worstcase_bald_with_confidence", "BALD rwc", "tab:blue", "-"),
                        ("independent_bald_with_confidence", "BALD top-k", "tab:blue", ":"),
                        ("worstcase_margin_with_confidence", "MARGIN rwc", "tab:orange", "-"),
                        ("independent_margin_with_confidence", "MARGIN top-k", "tab:orange", ":"),
                        ("batchbald_with_confidence", "BatchBALD", "tab:green", "-"),
                        ("random_with_confidence", "RANDOM", "black", ":"),
                    ]:
                        if dataset == "legend":
                            plt.plot([], [], label=label, color=color, linestyle=linestyle)
                        else:
                            # load simulation data
                            sim_file = os.path.join(
                                file_dir,
                                "results",
                                dataset,
                                f"batch_size={batch_size}_expert_accuracy={expert_accuracy}",
                                f"strategy={strategy}",
                            )
                            sim = np.load(f"{sim_file}.npz")["avp_test"]

                            x = np.linspace(0, 100, len(sim), endpoint=True)
                            value = sim.mean(-1)
                            lb = value - sim.std(-1) * 1.96 / np.sqrt(sim.shape[-1])
                            ub = value + sim.std(-1) * 1.96 / np.sqrt(sim.shape[-1])

                            # plot simulation data
                            plt.plot(
                                x + 1, value, label=label, color=color, linestyle=linestyle
                            )
                            plt.fill_between(
                                x + 1, lb.clip(0, 1), ub.clip(0, 1), alpha=0.1, color=color
                            )

                        if dataset == "legend":
                            plt.legend(loc="center", fontsize=10, frameon=False)
                            plt.axis("off")
                        else:
                            plt.title(f"{dataset}")
                            plt.grid(True)
                            plt.xscale("log")
                            plt.xticks(
                                [1, 2, 4, 11, 31, 101], ["0%", "1%", "3%", "10%", "30%", "100%"]
                            )
                            # plt.xlim(1, 11)
                            # plt.ylim(0, 1)
                            if i % 3 == 0:
                                plt.ylabel("AP")
                            if i >= 15:
                                plt.xlabel("Labelling Budget")
                except FileNotFoundError:
                    pass

            plt.tight_layout()
            save_dir = os.path.join(file_dir, "figures")
            save_path = os.path.join(
                save_dir, f"ablation_variants_bs={batch_size}_acc={expert_accuracy}.pdf"
            )
            os.makedirs(save_dir, exist_ok=True)
            plt.savefig(save_path, bbox_inches="tight")
            print(f"Saved figure to {save_path}")
            plt.close()

    # compare confidence-based and BALD-based variants
    for batch_size in [10, 5, 1]:
        for expert_accuracy in [1.0, 0.9, 0.75, 0.6]:
            plt.figure(figsize=(10, 12))
            for i, dataset in enumerate(
                odds_datasets.small_datasets_names
                + odds_datasets.medium_datasets_names
                + odds_datasets.large_datasets_names
                + ["legend"]
            ):
                try:
                    plt.subplot(6, 3, i + 1)
                    for strategy, label, color, linestyle in [
                        ("worstcase_bald_with_confidence", "BALD + confidence", "tab:blue", "-"),
                        ("worstcase_bald", "BALD", "tab:blue", ":"),
                        ("worstcase_margin_with_confidence", "MARGIN + confidence", "tab:orange", "-"),
                        ("worstcase_margin", "MARGIN", "tab:orange", ":"),
                        ("batchbald_with_confidence", "BatchBALD + confidence", "tab:green", "-"),
                        ("batchbald", "BatchBALD", "tab:green", ":"),
                        ("random_with_confidence", "RANDOM + confidence", "black", "-"),
                        ("random", "RANDOM", "black", ":"),
                    ]:
                        if dataset == "legend":
                            plt.plot([], [], label=label, color=color, linestyle=linestyle)
                        else:
                            # load simulation data
                            sim_file = os.path.join(
                                file_dir,
                                "results",
                                dataset,
                                f"batch_size={batch_size}_expert_accuracy={expert_accuracy}",
                                f"strategy={strategy}",
                            )
                            sim = np.load(f"{sim_file}.npz")["avp_test"]

                            x = np.linspace(0, 100, len(sim), endpoint=True)
                            value = sim.mean(-1)
                            lb = value - sim.std(-1) * 1.96 / np.sqrt(sim.shape[-1])
                            ub = value + sim.std(-1) * 1.96 / np.sqrt(sim.shape[-1])

                            # plot simulation data
                            plt.plot(
                                x + 1, value, label=label, color=color, linestyle=linestyle
                            )
                            plt.fill_between(
                                x + 1, lb.clip(0, 1), ub.clip(0, 1), alpha=0.1, color=color
                            )

                        if dataset == "legend":
                            plt.legend(loc="center", fontsize=10, frameon=False)
                            plt.axis("off")
                        else:
                            plt.title(f"{dataset}")
                            plt.grid(True)
                            plt.xscale("log")
                            plt.xticks(
                                [1, 2, 4, 11, 51, 101], ["0%", "1%", "3%", "10%", "30%", "100%"]
                            )
                            # plt.xlim(1, 11)
                            # plt.ylim(0, 1)
                            if i % 3 == 0:
                                plt.ylabel("AP")
                            if i >= 15:
                                plt.xlabel("Labelling Budget")
                except FileNotFoundError:
                    pass

            plt.tight_layout()
            save_dir = os.path.join(file_dir, "figures")
            save_path = os.path.join(
                save_dir, f"ablation_confidence_bs={batch_size}_acc={expert_accuracy}.pdf"
            )
            os.makedirs(save_dir, exist_ok=True)
            plt.savefig(save_path, bbox_inches="tight")
            print(f"Saved figure to {save_path}")
            plt.close()

