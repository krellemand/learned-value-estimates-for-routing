DATA_DIR = "data"


DATASETS = [

    {
        "name": "atsp_n20",
        "num_nodes": 20,

        # Desired TOTAL number of instances
        # 1,000 fixed validation/test instances plus 4,000 training instances,
        # plus 1,000 (indices 5000-5999) for the Experiment 1 second replicate.
        "target_samples": 6000,

        "time_limit_ms": 100,
        "save_batch_size": 100,

        # Base seed used for reproducible generation
        "base_seed": 42,

        "enabled": True,
    },
        {
        "name": "atsp_n30",
        "num_nodes": 30,
        "target_samples": 3000,
        "time_limit_ms": 100,
        "save_batch_size": 100,
        "base_seed": 42,
        "enabled": True,
    },

    {
        "name": "atsp_n40",
        "num_nodes": 40,
        "target_samples": 3000,
        "time_limit_ms": 100,
        "save_batch_size": 100,
        "base_seed": 42,
        "enabled": True,
    },

    # Later you can simply add another dataset:
    #
    # {
    #     "name": "atsp_n50",
    #     "num_nodes": 50,
    #     "target_samples": 6000,
    #     "time_limit_ms": 100,
    #     "save_batch_size": 100,
    #     "base_seed": 42,
    #     "enabled": True,
    # },
]