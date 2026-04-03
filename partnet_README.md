# PartNet Documentation
## Training Commands for PartNet

To train models on the PartNetMobility dataset using the provided experiment YAMLs, use the following commands:

### Baseline (with motion features)
```bash
python src/train.py experiment=semantic/partnetmobility_baseline_motion
```

### Baseline (no motion features)
```bash
python src/train.py experiment=semantic/partnetmobility_baseline_no_motion
```

### Our Approach (mesh-based partition, with motion features)
```bash
python src/train.py experiment=semantic/partnetmobility_ourapproach
```

### Our Approach (mesh-based partition, no motion features)
```bash
python src/train.py experiment=semantic/partnetmobility_ourapproach_no_motion
```

You can modify the YAML files in `configs/experiment/semantic/` to adjust hyperparameters, features, or logging as needed.

For more details on the data module configuration, see:
- `configs/datamodule/semantic/partnetmobility.yaml`
