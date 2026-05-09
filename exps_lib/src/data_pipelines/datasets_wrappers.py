from . import gsm8k
from . import boolq
from . import ai2_arc
from . import openbookqa
from . import qnli
from . import multi_nli
from . import piqa
from . import siqa


def get_dataset_functions(dataset_name):
    if dataset_name is None:
        raise ValueError("dataset_name must be provided.")

    normalized = dataset_name.strip().lower()

    if normalized == "gsm8k":
        return gsm8k.get_train_dataloader, gsm8k.get_test_accuracy

    if normalized == "boolq":
        return boolq.get_train_dataloader, boolq.compute_boolq_accuracy

    if normalized == "ai2_arc_c":
        return (
            lambda t, c: ai2_arc.get_train_dataloader(t, c, subset="ARC-Challenge"),
            lambda m, t, bs: ai2_arc.compute_arc_accuracy(
                m, t, bs, subset="ARC-Challenge"
            ),
        )

    if normalized == "ai2_arc_e":
        return (
            lambda t, c: ai2_arc.get_train_dataloader(t, c, subset="ARC-Easy"),
            lambda m, t, bs: ai2_arc.compute_arc_accuracy(
                m, t, bs, subset="ARC-Easy"
            ),
        )

    if normalized == "obqa":
        return openbookqa.get_train_dataloader, openbookqa.compute_obqa_accuracy

    if normalized == "qnli":
        return qnli.get_train_dataloader, qnli.compute_qnli_accuracy

    if normalized == "multi_nli":
        return multi_nli.get_train_dataloader, multi_nli.compute_multi_nli_accuracy

    if normalized == "siqa":
        return siqa.get_train_dataloader, siqa.compute_siqa_accuracy

    if normalized == "piqa":
        return piqa.get_train_dataloader, piqa.compute_piqa_accuracy

    raise ValueError(f"Unsupported dataset '{dataset_name}'")
