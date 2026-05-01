import argparse
import datetime
import pathlib

from rank_denoiser import config as config_module
from rank_denoiser import train


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',
                        type=pathlib.Path,
                        default=None,
                        help="Path to an optional config file. If no path is "
                        "provided the default config will be used")
    parser.add_argument('--output',
                        type=pathlib.Path,
                        default=pathlib.Path('./experiments'),
                        help="Path where to save the results of the experiment")
    args = parser.parse_args()

    if args.config is not None:
        config = config_module.load_config(args.config)
    else:
        config = config_module.Config()

    output_dir: pathlib.Path = args.output
    output_dir = (
        output_dir / f"{datetime.datetime.now().strftime('%y-%m-%d--%H-%M')}")
    output_dir.mkdir(parents=True, exist_ok=True)

    train(config, output_dir)
