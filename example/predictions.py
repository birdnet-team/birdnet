import birdnet

if __name__ == "__main__":
  model = birdnet.load("acoustic", "3.0", "onnx")
  result = model.predict("example/soundscape.wav")
  result.to_csv("example/predictions.csv")
