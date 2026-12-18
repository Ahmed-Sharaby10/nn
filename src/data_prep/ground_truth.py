"""
Canonical ground-truth texts extracted directly from:
  - target/neural_networks_handwriting_paragraphs.pdf (P01 - P20)
  - target/backpropagation_handwriting_math_samples.pdf (M01 - M20)

Run directly to export JSON files into processed_data/.
"""

import json
from pathlib import Path

PARAGRAPHS = {
    "P01": (
        "An artificial neural network is a computational model inspired by the way the human brain "
        "processes information. It consists of interconnected neurons arranged in layers, where each "
        "connection has an adjustable weight. Every neuron receives input values, combines them with "
        "weights and a bias, and applies an activation function. The resulting output is then passed to the "
        "next layer."
    ),
    "P02": (
        "A biological neuron receives signals from other neurons and produces an electrical response "
        "when the combined signals are strong enough. An artificial neuron follows a simplified "
        "mathematical idea. It takes several numerical inputs, multiplies each input by its corresponding "
        "weight, adds a bias, and sends the result through an activation function to produce its output."
    ),
    "P03": (
        "A feed forward neural network usually contains an input layer, one or more hidden layers, and "
        "an output layer. The input layer receives the features of a training example, while hidden layers "
        "process information through weighted connections. Finally, the output layer produces a "
        "prediction, such as a class label or a numerical value. Hidden layer sizes depend on the "
        "complexity of the problem."
    ),
    "P04": (
        "During forward propagation, input data moves through the network one layer at a time. Each "
        "neuron calculates a weighted sum, adds its bias, and applies an activation function. The output "
        "of one layer becomes the input of the following layer. This process continues until the network "
        "generates its final prediction at the output layer. The network does not change its parameters "
        "during this forward calculation."
    ),
    "P05": (
        "Weights and biases are the parameters that a neural network learns during training. A weight "
        "determines how strongly one input affects a neuron, while a bias shifts the neuron's weighted "
        "sum before activation. The network starts with initial parameter values and gradually adjusts "
        "them to reduce prediction errors on the training data. These learned values determine how "
        "information flows through the network."
    ),
    "P06": (
        "An activation function determines how a neuron transforms its input into an output. It "
        "introduces non-linearity, allowing a neural network to learn complex relationships instead of "
        "behaving like a simple linear model. Common choices include sigmoid, hyperbolic tangent, and "
        "ReLU. The choice of activation function can affect both learning speed and model performance. "
        "A network can use different activation functions in different layers."
    ),
    "P07": (
        "The sigmoid function maps any real-valued input to a value between zero and one. Because its "
        "output can be interpreted as a probability, it is often used in the output layer of binary "
        "classification networks. However, for very large positive or negative inputs, its derivative "
        "becomes small, which may slow down learning. This behavior is known as the vanishing "
        "gradient problem."
    ),
    "P08": (
        "The Rectified Linear Unit, usually called ReLU, returns zero when its input is negative and "
        "returns the input itself when it is positive. This simple operation is efficient to compute and is "
        "widely used in hidden layers. ReLU can help reduce the vanishing gradient problem, although "
        "some neurons may stop learning when their outputs remain zero."
    ),
    "P09": (
        "The output layer produces the final result of a neural network, and its design depends on the "
        "task. A regression model may use one neuron to predict a continuous value. A binary classifier "
        "may use a sigmoid output, while a multiclass classifier often uses several output neurons with a "
        "softmax function to represent class probabilities. The final values depend on the task "
        "requirements."
    ),
    "P10": (
        "A loss function measures the difference between a network's prediction and the correct target. "
        "During training, the model attempts to minimize this value by changing its weights and biases. "
        "Mean Squared Error is commonly used for regression, whereas cross entropy is widely used for "
        "classification. The selected loss function should match the learning task. A lower loss generally "
        "indicates predictions closer to the targets."
    ),
    "P11": (
        "Training a neural network requires repeating a sequence of computational steps over the "
        "available examples. The model first performs forward propagation to produce predictions, then "
        "calculates the loss by comparing predictions with target values. Backpropagation computes "
        "gradients, and an optimizer uses these gradients to update the model parameters for the next "
        "iteration. These steps are repeated for many batches and epochs until training is complete."
    ),
    "P12": (
        "Backpropagation is an algorithm that calculates how the loss changes with respect to each "
        "weight and bias in a neural network. It begins with the error at the output layer and propagates "
        "information backward through the hidden layers. The resulting gradients indicate how each "
        "parameter should change to reduce the prediction error. The algorithm relies on the chain rule "
        "from differential calculus."
    ),
    "P13": (
        "The chain rule is essential for calculating gradients in a neural network with several connected "
        "operations. It expresses the derivative of a composite function as a product of local derivatives. "
        "During backpropagation, the chain rule allows the network to trace how a small change in one "
        "weight affects the final loss. This makes it possible to train networks even when they contain "
        "many layers."
    ),
    "P14": (
        "At the output layer, backpropagation starts by comparing the predicted value with the target "
        "value. The difference contributes to the error signal, which is combined with the derivative of "
        "the output activation function. This calculation produces the output layer gradient and provides "
        "the information needed to update its weights and biases. The same process is applied to every "
        "output neuron in the network."
    ),
    "P15": (
        "The error at a hidden layer depends on the errors in the layer that follows it. Backpropagation "
        "uses the connecting weights to send error information toward earlier layers, then multiplies it "
        "by the derivative of the hidden activation function. This calculation estimates how strongly each "
        "hidden neuron contributed to the final loss. The gradients are then used to adjust the weights "
        "connected to that neuron."
    ),
    "P16": (
        "Gradient descent is an optimization method that updates model parameters in the direction that "
        "reduces the loss. It uses the gradient to determine which direction increases the loss most "
        "quickly, then moves the weights in the opposite direction. Repeating these updates can "
        "gradually improve the network's predictions on the training examples. The process continues "
        "until a stopping condition or training limit is reached."
    ),
    "P17": (
        "The learning rate controls the size of each parameter update during gradient descent. If the "
        "learning rate is too large, the loss may fluctuate or increase instead of decreasing. If it is too "
        "small, training may progress very slowly. Choosing a suitable learning rate is therefore "
        "important for stable and efficient neural network training. It is often selected through "
        "experiments on a validation dataset."
    ),
    "P18": (
        "An epoch is one complete pass through all examples in the training dataset. In mini-batch "
        "training, the examples are divided into smaller groups, and the model updates its parameters "
        "after processing each group. Batch size affects memory use, training speed, and the noise in "
        "gradient estimates, so it is an important training setting. The model usually processes every "
        "mini-batch once during each epoch."
    ),
    "P19": (
        "Overfitting happens when a neural network performs very well on its training examples but "
        "fails to generalize to new data. The model may learn noise or details that are specific to the "
        "training set. Techniques such as dropout, regularization, data augmentation, and early stopping "
        "can help improve performance on unseen examples. A separate validation dataset can reveal "
        "when overfitting begins."
    ),
    "P20": (
        "Weight initialization sets the starting values of the parameters before a neural network begins "
        "training. Poor initial values can make activations or gradients become extremely large or very "
        "small across layers. Xavier and He initialization are common methods designed to maintain "
        "suitable signal magnitudes and support more stable learning in deep networks. Good "
        "initialization does not guarantee success, but it provides a useful starting point."
    ),
}

MATH_SAMPLES = {
    "M01": {
        "title": "Forward Pass: Hidden Layer",
        "lines": [
            "z1 = w1*x1 + w2*x2 + b1",
            "a1 = sigmoid(z1)",
            "z2 = w3*a1 + b2",
        ],
    },
    "M02": {
        "title": "Prediction and Loss",
        "lines": [
            "yPred = sigmoid(z2)",
            "error = yPred - yTrue",
            "loss = 0.5 * error * error",
        ],
    },
    "M03": {
        "title": "Output Delta",
        "lines": [
            "sigmoidPrime = yPred * (1 - yPred)",
            "dL/dyPred = yPred - yTrue",
            "deltaOut = (dL/dyPred) * sigmoidPrime",
        ],
    },
    "M04": {
        "title": "Output Layer Gradients",
        "lines": [
            "dL/dw3 = deltaOut * a1",
            "dL/db2 = deltaOut",
            "dL/dz2 = deltaOut",
        ],
    },
    "M05": {
        "title": "Error Passed to a Hidden Neuron",
        "lines": [
            "dL/da1 = deltaOut * w3",
            "da1/dz1 = a1 * (1 - a1)",
            "delta1 = (dL/da1) * (da1/dz1)",
        ],
    },
    "M06": {
        "title": "Hidden Layer Weight Gradients",
        "lines": [
            "dL/dw1 = delta1 * x1",
            "dL/dw2 = delta1 * x2",
            "dL/db1 = delta1",
        ],
    },
    "M07": {
        "title": "Chain Rule: Output Weight",
        "lines": [
            "dL/dw3 = (dL/dz2) * (dz2/dw3)",
            "dz2/dw3 = a1",
            "dz2/db2 = 1",
        ],
    },
    "M08": {
        "title": "Chain Rule: Prediction Error",
        "lines": [
            "dL/dyPred = yPred - yTrue",
            "dyPred/dz2 = yPred * (1 - yPred)",
            "dL/dz2 = (dL/dyPred) * (dyPred/dz2)",
        ],
    },
    "M09": {
        "title": "Chain Rule: Hidden Neuron",
        "lines": [
            "dz2/da1 = w3",
            "dL/da1 = (dL/dz2) * (dz2/da1)",
            "dL/dz1 = (dL/da1) * (da1/dz1)",
        ],
    },
    "M10": {
        "title": "Derivatives of a Hidden Neuron",
        "lines": [
            "da1/dz1 = a1 * (1 - a1)",
            "dz1/dw1 = x1",
            "dL/dw1 = (dL/dz1) * (dz1/dw1)",
        ],
    },
    "M11": {
        "title": "Bias Gradients",
        "lines": [
            "dz1/db1 = 1",
            "dL/db1 = (dL/dz1) * (dz1/db1)",
            "dL/db2 = (dL/dz2) * (dz2/db2)",
        ],
    },
    "M12": {
        "title": "Gradient Descent: Output Layer",
        "lines": [
            "w3New = w3 - learningRate * dL/dw3",
            "b2New = b2 - learningRate * dL/db2",
            "w3Change = w3New - w3",
        ],
    },
    "M13": {
        "title": "Gradient Descent: Hidden Layer",
        "lines": [
            "w1New = w1 - learningRate * dL/dw1",
            "w2New = w2 - learningRate * dL/dw2",
            "b1New = b1 - learningRate * dL/db1",
        ],
    },
    "M14": {
        "title": "ReLU Backpropagation",
        "lines": [
            "a1 = max(0, z1)",
            "reluPrime = 1 if z1 > 0 else 0",
            "delta1 = (dL/da1) * reluPrime",
        ],
    },
    "M15": {
        "title": "Sigmoid Backpropagation",
        "lines": [
            "sigmoidPrime = a1 * (1 - a1)",
            "delta1 = (dL/da1) * sigmoidPrime",
            "dL/dw1 = delta1 * x1",
        ],
    },
    "M16": {
        "title": "Mini-Batch Gradients",
        "lines": [
            "gradW1 = mean(gradW1Sample1, gradW1Sample2)",
            "gradB1 = mean(gradB1Sample1, gradB1Sample2)",
            "w1New = w1 - learningRate * gradW1",
        ],
    },
    "M17": {
        "title": "Momentum Update",
        "lines": [
            "velocityW1 = momentum * velocityW1 + gradW1",
            "w1New = w1 - learningRate * velocityW1",
            "velocityB1 = momentum * velocityB1 + gradB1",
        ],
    },
    "M18": {
        "title": "Error Through Multiple Layers",
        "lines": [
            "deltaHidden2 = (deltaOut * wOut) * sigmoidPrime2",
            "deltaHidden1 = (deltaHidden2 * wHidden) * sigmoidPrime1",
            "gradWHidden = deltaHidden2 * activationPrev",
        ],
    },
    "M19": {
        "title": "Gradient and Bias Update",
        "lines": [
            "gradient = dL/dw1",
            "w1New = w1 - learningRate * gradient",
            "b1New = b1 - learningRate * dL/db1",
        ],
    },
    "M20": {
        "title": "Complete Backpropagation Step",
        "lines": [
            "delta1 = (dL/da1) * (da1/dz1)",
            "dL/dw1 = delta1 * x1",
            "dL/db1 = delta1",
        ],
    },
}


def get_all_unique_chars() -> str:
    """Return sorted string of every unique character across P01-P20 and M01-M20."""
    chars = set()
    for text in PARAGRAPHS.values():
        chars.update(text)
    for item in MATH_SAMPLES.values():
        for line in item["lines"]:
            chars.update(line)
    return "".join(sorted(chars))


def export_ground_truth(out_dir: Path = Path("processed_data")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    p_path = out_dir / "ground_truth_paragraphs.json"
    m_path = out_dir / "ground_truth_math.json"
    v_path = out_dir / "charset.txt"

    p_path.write_text(json.dumps(PARAGRAPHS, indent=2, ensure_ascii=False), encoding="utf-8")
    m_path.write_text(json.dumps(MATH_SAMPLES, indent=2, ensure_ascii=False), encoding="utf-8")
    charset = get_all_unique_chars()
    v_path.write_text(charset, encoding="utf-8")

    print(f"Exported {len(PARAGRAPHS)} paragraphs -> {p_path}")
    print(f"Exported {len(MATH_SAMPLES)} math blocks ({sum(len(v['lines']) for v in MATH_SAMPLES.values())} lines) -> {m_path}")
    print(f"Unique charset ({len(charset)} chars): {repr(charset)}")


if __name__ == "__main__":
    export_ground_truth()
