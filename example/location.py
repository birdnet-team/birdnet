import birdnet

model = birdnet.load("geo", "3.0", "onnx")
result = model.predict(42.5, -76.45, week=20)
result.to_csv("example/location.csv")
