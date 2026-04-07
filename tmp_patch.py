from pathlib import Path

path = Path(r"c:\\Users\\Administrator\\Desktop\\ultralytics-main\\ultralytics\\utils\\loss.py")
text = path.read_text()

old = "        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(\n            (self.reg_max * 4, self.nc), 1\n        )\n"

new = "        trimmed_feats = []\n        extra_detect_channels = False\n        for xi in feats:\n            if xi.shape[1] > self.no:\n                trimmed_feats.append(xi[:, : self.no, ...])\n                extra_detect_channels = True\n            else:\n                trimmed_feats.append(xi)\n\n        if extra_detect_channels and not hasattr(self, \"_warned_extra_channels\"):\n            print(\"[v8DetectionLoss] extra prediction channels detected, keeping only detection outputs for standard loss.\")\n            self._warned_extra_channels = True\n\n        feats = trimmed_feats\n\n        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(\n            (self.reg_max * 4, self.nc), 1\n        )\n"

if old not in text:
    raise SystemExit("target block not found in loss.py")

path.write_text(text.replace(old, new, 1))
