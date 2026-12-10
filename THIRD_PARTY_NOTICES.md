# Third-party notices

Adapter, configuration, processors and tests derived from the LeRobot prototype
retain their Apache-2.0 notices. Original SeGo-WAM model code is vendored from
[RainyRobo/SeGo-WAM](https://github.com/RainyRobo/SeGo-WAM), revision
`40ef914a7bfdb8650bc19629f05e3a1266daa83b`, under MIT, with additional upstream
licenses described in `src/lerobot_policy_segowam/_model/NOTICE`.

Included in both wheel and sdist:

- SeGo-WAM MIT license and attribution: `_model/LICENSE`, `_model/NOTICE`.
- FastWAM MIT: `_model/licenses/FastWAM-MIT.txt`.
- Wan Apache-2.0: `_model/models/wan22/LICENSE`, `NOTICE`.
- S-VAE Apache-2.0: `_model/models/semantic/svae/LICENSE`, `NOTICE`.
- DINOv3 license: `_model/dinov3/LICENSE.md`. This license has additional terms;
  the top-level Apache-2.0 license does not replace them.

Weights and datasets are **not included in this Python package**. The converted
base weights are distributed separately as [RoboTwin-Clean2Random](https://huggingface.co/RainyBot/SeGo-WAM-LeRobot-RoboTwin-Clean2Random)
and [RoboTwin-Full](https://huggingface.co/RainyBot/SeGo-WAM-LeRobot-RoboTwin-Full), with all component notices. The publishing team confirmed authorization to
redistribute the combined components, including PrismWAM depth VAE, on 2026-12-10.
The PrismWAM Hub snapshot has no standalone weight-license declaration; its
GitHub MIT software license is not substituted for a weight license. Original
DINOv3, Wan, S-VAE, tokenizer and other component terms remain applicable. The
combined model is not offered under one blanket MIT or Apache-2.0 license.

The vendored architecture retains source numerical behavior. Changes include
package-local imports, formatting, registered frozen encoders, standard PyTorch
state serialization, and removal of the legacy model asset downloader.
