"""Demo only: always choose the first option. No model, GPU, or network calls."""


def solve(question):
    return {
        "prediction": question["options"][0]["id"],
        "trace": [{"stage": "demo", "message": "Chose the first option without using a model."}],
    }
