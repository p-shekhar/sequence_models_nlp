from __future__ import annotations

import argparse
import warnings
warnings.filterwarnings("ignore", category=UserWarning)



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="sequence models NLP - CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser(
        "train-nplm",
        add_help=False,
        help="Train Bengio-style Neural Probabilistic Language Model.",
    )
    train_parser.add_argument(
        "-h",
        "--help",
        action="store_true",
        dest="train_help",
        help="Show train-nplm help message.",
    )
    use_parser = subparsers.add_parser(
        "use-nplm",
        add_help=False,
        help="Use a trained NPLM checkpoint for prediction/generation.",
    )
    use_parser.add_argument(
        "-h",
        "--help",
        action="store_true",
        dest="use_help",
        help="Show use-nplm help message.",
    )
    train_rnn_parser = subparsers.add_parser(
        "train-rnn",
        add_help=False,
        help="Train simple RNN language model.",
    )
    train_rnn_parser.add_argument(
        "-h",
        "--help",
        action="store_true",
        dest="train_rnn_help",
        help="Show train-rnn help message.",
    )
    use_rnn_parser = subparsers.add_parser(
        "use-rnn",
        add_help=False,
        help="Use a trained RNN checkpoint for prediction/generation.",
    )
    use_rnn_parser.add_argument(
        "-h",
        "--help",
        action="store_true",
        dest="use_rnn_help",
        help="Show use-rnn help message.",
    )
    train_lstm_parser = subparsers.add_parser(
        "train-lstm",
        add_help=False,
        help="Train simple LSTM language model.",
    )
    train_lstm_parser.add_argument(
        "-h",
        "--help",
        action="store_true",
        dest="train_lstm_help",
        help="Show train-lstm help message.",
    )
    use_lstm_parser = subparsers.add_parser(
        "use-lstm",
        add_help=False,
        help="Use a trained LSTM checkpoint for prediction/generation.",
    )
    use_lstm_parser.add_argument(
        "-h",
        "--help",
        action="store_true",
        dest="use_lstm_help",
        help="Show use-lstm help message.",
    )
    return parser



def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args, remaining = parser.parse_known_args(argv)

    if args.command == "train-nplm":
        from src.train import train_nplm

        if args.train_help:
            return train_nplm.main(["--help"])
        return train_nplm.main(remaining)
    if args.command == "use-nplm":
        from scripts import use_nplm

        if args.use_help:
            return use_nplm.main(["--help"])
        return use_nplm.main(remaining)
    if args.command == "train-rnn":
        from src.train import train_rnn

        if args.train_rnn_help:
            return train_rnn.main(["--help"])
        return train_rnn.main(remaining)
    if args.command == "use-rnn":
        from scripts import use_rnn

        if args.use_rnn_help:
            return use_rnn.main(["--help"])
        return use_rnn.main(remaining)
    if args.command == "train-lstm":
        from src.train import train_lstm

        if args.train_lstm_help:
            return train_lstm.main(["--help"])
        return train_lstm.main(remaining)
    if args.command == "use-lstm":
        from scripts import use_lstm

        if args.use_lstm_help:
            return use_lstm.main(["--help"])
        return use_lstm.main(remaining)
    parser.error(f"Unknown command: {args.command}")
    return 2

if __name__ == "__main__":
    raise SystemExit(main())
