# License for the released model weights

The file `pi05-libero-pro-v3ir-action-expert.safetensors` (attached to this repository's
[v3.ir release](https://github.com/adm080/libero-pro-search-distill/releases/tag/v3.ir)) contains
**modified weights** of the action expert of π0.5, from
[`lerobot/pi05_libero_base`](https://huggingface.co/lerobot/pi05_libero_base) (revision
`5fcf06fc42b6717e22ab885fd381a096574b12c7`), LeRobot's PyTorch conversion of Physical Intelligence's
`pi05_libero` checkpoint ([openpi](https://github.com/Physical-Intelligence/openpi)).

**Modification:** Munarbek Aidaraliev fine-tuned all 430,098,464 action-expert parameters on robot
episodes collected in the LIBERO-PRO simulator, as described in the [README](../README.md).
All other parts of the model are unchanged and are not included here.

π0.5 builds on Google's PaliGemma, and the LeRobot π0.5 LIBERO model cards are published under the
Gemma license. These weights are therefore distributed as a Model Derivative under the same terms:

> Gemma is provided under and subject to the Gemma Terms of Use found at
> [ai.google.dev/gemma/terms](https://ai.google.dev/gemma/terms).

Use of these weights is subject to the
[Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy), which is
incorporated by reference into the Gemma Terms of Use. If you redistribute these weights or a
derivative of them, you must pass these terms on.

The MIT license in [`LICENSE`](../LICENSE) covers this repository's code and documents, not the weights.
