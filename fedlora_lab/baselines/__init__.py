"""LoRA baselines for the language experiment."""
from . import centralized, fedit, ffalora, flexlora, flora

BASELINES = {
    "centralized": centralized,
    "fedit": fedit,
    "ffalora": ffalora,
    "flexlora": flexlora,
    "flora": flora,
}
