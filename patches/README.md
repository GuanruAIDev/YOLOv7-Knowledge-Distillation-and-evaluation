# yolov7 patches

`yolov7/` is vendored from WongKinYiu/yolov7 @ `a207844` (tools/, paper/, figure/, deploy/ removed).

- `0001-ota-loss-empty-level-device.patch`: `build_targets` in `utils/loss.py` hard-codes `cuda:0`
  for empty levels, which breaks CPU runs (and is wrong on other GPUs). Changed to `targets.device`.

To bump upstream: copy the new tree over `yolov7/`, reapply with
`patch -p1 -d yolov7 < patches/<file>`, update `YOLOV7_COMMIT` in `kd/_vendor.py`.
