"""Public clients use the Rust-owned exact VJP and opaque forward token."""
import gc
import json
import os
import unittest
import spiraltorch as st


def plan(gain=2., shape=(2, 2, 1)):
    model = st.nn.Sequential()
    model.add(st.nn.Scaler.from_gain("gain", st.Tensor(1, 1, [gain])))
    model.add(st.nn.Relu())
    return model.inference_plan(shape).fuse_pointwise()


def read(tensor):
    return tensor.snapshot().read_values()


class Surface(unittest.TestCase):
    def test_cpu_exports_and_no_forged_tokens(self):
        from spiraltorch.nn import ResidentGraphAutograd, GraphForward, GraphGradients
        for cls in (ResidentGraphAutograd, GraphForward, GraphGradients):
            self.assertIs(cls, getattr(st.nn, cls.__name__))
            with self.assertRaises(TypeError):
                cls()
        if not st.wgpu_kernel_reports_available():
            with self.assertRaisesRegex(NotImplementedError, "wgpu"):
                plan().compile_graph_autograd_wgpu()


@unittest.skipUnless(os.environ.get("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS") == "1", "real WGPU opt-in")
class Gpu(unittest.TestCase):
    def test_prediction_versions_are_owning_across_reuse_and_updates(self):
        for dense in (False, True):
            parameters = ([{"role": "weight", "shape": [2, 2], "values": [2., 0., 0., 2.]},
                           {"role": "bias", "shape": [2], "values": [0., 0.]}] if dense else
                          [{"role": "gain", "shape": [2], "values": [2., 2.]}])
            stages = ([{"kind": "linear", "weight": 0, "bias": 1, "gelu": False}] if dense else
                      [{"kind": "pointwise", "parameters": [0], "steps": [
                          {"op": "multiply", "rhs": 1}, {"op": "relu", "rhs": None}]}])
            source = st.nn.InferencePlan.from_json(json.dumps({"schema": "spiraltorch.nn.inference_plan.v2",
                "input_shape": [1, 3, 2], "parameters": parameters, "stages": stages}))
            for learning in (False, True):
                gpu = (source.compile_graph_learner_wgpu(gradient_policy="exact") if learning else
                       source.compile_graph_autograd_wgpu())
                device = gpu.tensor_device()
                with self.subTest(dense=dense, learning=learning):
                    self.check_bound_forward(gpu, device, dense, learning)
                gpu.upload_values([1.] * 6)
                forward = gpu.forward()
                view = forward.prediction_tensor().reshape([6])
                pending = view.snapshot()
                del forward
                held = []
                for value in range(2, 8):
                    gpu.upload_values([float(value)] * 6)
                    held.append(gpu.forward().prediction_tensor())
                gpu.upload_values([float.fromhex("0x1.fffffep+127")] * 6)
                bad = gpu.forward().prediction_tensor().snapshot()
                for _ in range(12):
                    gpu.upload_values([1.] * 6)
                    fresh = gpu.forward()
                    self.assertEqual(read(fresh.prediction_tensor()), [2.] * 6)
                    del fresh
                if learning:
                    forward = gpu.forward()
                    gradient = gpu.backward(forward, device.upload([1, 3, 2], [1.] * 6))
                    gpu.sgd(gradient, .1)
                    self.assertEqual(gpu.update_snapshot().read(), 1)
                    self.assertNotEqual(read(gpu.forward().prediction_tensor()), [2.] * 6)
                    del forward, gradient
                del gpu, device
                gc.collect()
                self.assertEqual(pending.read_values(), [2.] * 6)
                self.assertEqual(read(view), [2.] * 6)
                for value, tensor in enumerate(held, 2):
                    self.assertEqual(read(tensor), [2. * value] * 6)
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    bad.read_values()

    def check_bound_forward(self, gpu, device, dense, learning):
        source = device.upload([1, 1, 2], [1., 3.]).broadcast_to([1, 3, 2])
        seed = device.upload([1, 3, 2], [1.] * 6)
        gpu.set_input_tensor(source)
        split = gpu.forward()
        bound = gpu.forward_with_input(source)
        del source
        with self.assertRaises(ValueError):
            gpu.forward_with_input(seed.reshape([6]))
        with self.assertRaisesRegex(ValueError, "token"):
            gpu.backward(split, seed)
        self.assertEqual((gpu.input_generation, gpu.submitted_forwards, gpu.submitted_backwards), (2, 2, 0))
        self.assertEqual((bound.input_generation, bound.submitted_forward), (2, 2))
        gradients = gpu.backward(bound, seed)
        for token in (split, bound):
            self.assertEqual(read(token.prediction_tensor()), [2., 6.] * 3)
        self.assertEqual(read(gradients.input_gradient_tensor()), [2.] * 6)
        self.assertEqual(read(gradients.parameter_gradient_tensor(0)),
                         [3., 3., 9., 9.] if dense else [3., 9.])
        if dense:
            self.assertEqual(read(gradients.parameter_gradient_tensor(1)), [3., 3.])
        if learning:
            self.assertEqual(gpu.submitted_updates, 0)

    def test_resident_seed_exact_vjp_repeat_and_ownership(self):
        gpu = plan().compile_graph_autograd_wgpu()
        device = gpu.tensor_device()
        self.assertNotEqual(gpu.adapter_info()["device_type"], "Cpu")
        self.assertEqual((gpu.input_shape, gpu.output_shape, gpu.stage_count, gpu.parameter_count), ((2, 2, 1), (2, 2, 1), 1, 1))
        gpu.set_input_tensor(device.upload([2, 2, 1], [-2., -0., 1., 2.]))
        forward = gpu.forward()
        prediction = forward.prediction_tensor()
        cotangent = prediction.mul(device.upload([], [.5]))
        grads = gpu.backward(forward, cotangent)
        self.assertEqual((grads.input_generation, grads.submitted_forward, grads.submitted_backward), (1, 1, 1))
        self.assertEqual((forward.input_generation, forward.submitted_forward), (1, 1))
        self.assertEqual(read(grads.input_gradient_tensor()), [0., 0., 2., 4.])
        self.assertEqual(read(grads.parameter_gradient_tensor(0)), [5.])  # no extra row average
        self.assertEqual(grads.parameter_count, 1)
        for index in (-1, 1):
            with self.assertRaises((IndexError, OverflowError)):
                grads.parameter_gradient_tensor(index)
        zero = gpu.backward(forward, device.upload([], [0.]).broadcast_to([2, 2, 1]))
        self.assertEqual(read(zero.parameter_gradient_tensor(0)), [0.])
        self.assertEqual((gpu.input_generation, gpu.submitted_forwards, gpu.submitted_backwards), (1, 1, 2))
        fresh = gpu.forward()
        with self.assertRaisesRegex(ValueError, "token"):
            gpu.backward(forward, cotangent)
        self.assertEqual(read(fresh.prediction_tensor()), read(prediction))
        gpu.upload_values([0.] * 4)
        del gpu, device, forward, fresh, zero
        gc.collect()
        self.assertEqual(read(prediction), [0., 0., 2., 4.])
        self.assertEqual(read(grads.parameter_gradient_tensor(0)), [5.])

    def test_bad_seed_recovery_does_not_mask_forward_failure(self):
        gpu = plan().compile_graph_autograd_wgpu()
        other = plan().compile_graph_autograd_wgpu()
        device = gpu.tensor_device()
        with self.assertRaises(ValueError): gpu.forward()
        gpu.upload_values([1.] * 4)
        other.upload_values([1.] * 4)
        forward, alien = gpu.forward(), other.forward()
        seed = device.upload([2, 2, 1], [1.] * 4)
        for call in (lambda: gpu.backward(alien, seed), lambda: gpu.upload_values([]),
                     lambda: gpu.upload_values([float("nan")] * 4),
                     lambda: gpu.backward(forward, seed.reshape([4])),
                     lambda: gpu.set_input_tensor(seed.reshape([4]))):
            with self.assertRaises(ValueError): call()
        self.assertEqual((gpu.input_generation, gpu.submitted_forwards, gpu.submitted_backwards), (1, 1, 0))
        poisoned = seed.mul(device.upload([], [float.fromhex("0x1.fffffep+127")])).mul(device.upload([], [2.]))
        bad = gpu.backward(forward, poisoned)
        good = gpu.backward(forward, seed)
        self.assertEqual(read(good.parameter_gradient_tensor(0)), [4.])
        self.assertEqual(read(forward.prediction_tensor()), [2.] * 4)
        for value in (bad.input_gradient_tensor(), bad.parameter_gradient_tensor(0)):
            with self.assertRaisesRegex(ValueError, "non-finite"): read(value)
        gpu.set_input_tensor(poisoned)
        with self.assertRaises(ValueError): gpu.backward(forward, seed)
        invalid = gpu.forward()
        zero = seed.mul(device.upload([], [0.]))
        invalid_grad = gpu.backward(invalid, zero)
        gpu.upload_values([1.] * 4)
        fresh = gpu.forward()
        self.assertEqual(read(gpu.backward(fresh, seed).parameter_gradient_tensor(0)), [4.])
        for value in (invalid.prediction_tensor(), invalid_grad.input_gradient_tensor(), invalid_grad.parameter_gradient_tensor(0)):
            with self.assertRaisesRegex(ValueError, "non-finite"): read(value)


if __name__ == "__main__":
    unittest.main()
