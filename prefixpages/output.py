from .linear import project


def logits(model, context):
    return project(model.embeddings, context)
