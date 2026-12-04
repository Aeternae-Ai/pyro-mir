"""Insert a single public MIR patch in a saved ComfyUI API prompt."""
import argparse
import json
from pathlib import Path

def insert(graph, model, vae, image, consumer, slot="model"):
    graph = {key: dict(node, inputs=dict(node.get("inputs", {}))) for key, node in graph.items()}
    for item in (model, vae, image, consumer):
        if item not in graph:
            raise ValueError(f"Node not found: {item}")
    old = graph[consumer]["inputs"].get(slot)
    if not isinstance(old, list) or len(old) != 2 or old[0] != model or not isinstance(old[1], int):
        raise ValueError("The selected consumer input must already point to the selected MODEL node")
    def link(node):
        return [node, 0]
    number = max((int(k) for k in graph if k.isascii() and k.isdecimal()), default=0)+1
    mid = str(number)
    graph[mid] = {"class_type":"PyroMIRReferenceSingle", "inputs":{
        "model":old, "vae":link(vae), "clean_identity_references":link(image),
        "enabled":True, "mir_checkpoint":"initialized no-op"}}
    graph[consumer]["inputs"][slot] = link(mid)
    return graph

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("input","output","model","vae","image","consumer"):
        cli.add_argument(arg)
    cli.add_argument("--slot",default="model")
    args = cli.parse_args()
    source = json.loads(Path(args.input).read_text(encoding="utf-8-sig"))
    graph = source.get("prompt", source)
    graph = insert(graph,args.model,args.vae,args.image,args.consumer,args.slot)
    if "prompt" in source:
        graph = dict(source,prompt=graph)
    with Path(args.output).open("x", encoding="utf-8") as f:
        json.dump(graph, f, indent=2)
        f.write("\n")

if __name__=="__main__":
    main()

