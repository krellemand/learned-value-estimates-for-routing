import h5py
import torch

from torch.utils.data import Dataset


class ATSPDataset(Dataset):

    def __init__(
        self,
        file_path,
        split="train",
        num_samples=None,
        train_ratio=0.8,
        val_ratio=0.1,
    ):
        """
        HDF5-backed ATSP dataset.
        """

        self.file_path = file_path

        with h5py.File(
            file_path,
            "r",
        ) as f:

            total_samples = len(
                f["cost_matrix"]
            )

        train_end = int(
            total_samples
            * train_ratio
        )

        val_end = (
            train_end
            + int(
                total_samples
                * val_ratio
            )
        )

        if split == "train":

            start = 0
            end = train_end

        elif split == "val":

            start = train_end
            end = val_end

        elif split == "test":

            start = val_end
            end = total_samples

        else:

            raise ValueError(
                "split must be "
                "'train', 'val', or 'test'"
            )

        available_samples = (
            end - start
        )

        if num_samples is None:

            num_samples = (
                available_samples
            )

        if (
            num_samples
            > available_samples
        ):

            raise ValueError(
                f"Requested {num_samples} "
                f"{split} samples, but only "
                f"{available_samples} "
                "are available."
            )

        if num_samples <= 0:

            raise ValueError(
                "num_samples must be "
                "greater than 0."
            )

        self.indices = list(
            range(
                start,
                start + num_samples,
            )
        )

        self.split = split

        # Open lazily
        self.h5_file = None


    def __len__(self):

        return len(
            self.indices
        )


    def __getitem__(
        self,
        idx,
    ):

        if self.h5_file is None:

            self.h5_file = (
                h5py.File(
                    self.file_path,
                    "r",
                )
            )

        actual_idx = (
            self.indices[idx]
        )

        matrix = self.h5_file[
            "cost_matrix"
        ][actual_idx]

        tour = self.h5_file[
            "tour"
        ][actual_idx]

        step_costs = self.h5_file[
            "step_costs"
        ][actual_idx]

        return {
            "cost_matrix":
                torch.tensor(
                    matrix,
                    dtype=torch.float32,
                ),

            "tour":
                torch.tensor(
                    tour,
                    dtype=torch.long,
                ),

            "step_costs":
                torch.tensor(
                    step_costs,
                    dtype=torch.float32,
                ),
        }