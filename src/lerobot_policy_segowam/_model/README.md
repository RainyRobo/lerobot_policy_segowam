# Source provenance

Adapted from https://github.com/RainyRobo/SeGo-WAM at `40ef914a7bfdb8650bc19629f05e3a1266daa83b`.
Model operations and checkpoint keys are preserved. Imports are namespaced under
`lerobot_policy_segowam._model`; DINOv3 uses local imports instead of `sys.path`.
Repository hooks normalize whitespace and modernize Python annotation syntax.

The root LICENSE and NOTICE describe the MIT and third-party components.
Wan and S-VAE retain their adjacent licenses; DINOv3 retains its own license.
PrismWAM weights are loaded separately and are not redistributed.

Plugin migration registers frozen encoders, removes the legacy downloader and
uses ordinary PyTorch state_dict serialization. See the repository migration audit.
