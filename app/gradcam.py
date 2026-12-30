"""Grad-CAM explainability utilities."""

import cv2
import numpy as np
import torch


def generate_gradcam(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    target_layer: torch.nn.Module,
    output_size: tuple[int, int] = (224, 224),
    return_prob: bool = False,
):
    """Compute a normalized Grad-CAM activation map for a single image tensor.

    Hooks are always removed after execution to avoid memory leaks and slowdowns.
    """
    model.eval()
    gradients: list[torch.Tensor] = []
    activations: list[torch.Tensor] = []

    def forward_hook(_module, _inp, output):
        activations.append(output.detach())

    def backward_hook(_module, _grad_in, grad_out):
        if grad_out and grad_out[0] is not None:
            gradients.append(grad_out[0].detach())

    forward_handle = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_full_backward_hook(backward_hook)

    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            output = model(image_tensor)
            score = output[:, 0].sum()
            prob = torch.sigmoid(output[:, 0]).item()
            score.backward()
    finally:
        forward_handle.remove()
        backward_handle.remove()

    if not gradients or not activations:
        cam = np.zeros(output_size, dtype=np.float32)
        return (cam, prob) if return_prob else cam

    grads = gradients[0].cpu().numpy()[0]
    acts = activations[0].cpu().numpy()[0]

    weights = np.mean(grads, axis=(1, 2))
    cam = np.tensordot(weights, acts, axes=(0, 0)).astype(np.float32)

    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, output_size)

    cam_min = float(cam.min())
    cam = cam - cam_min
    cam_max = float(cam.max())
    cam = cam / (cam_max + 1e-8)

    if return_prob:
        return cam, float(prob)
    return cam
