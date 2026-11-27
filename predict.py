"""Offline inference using exported JSON trees and only the Python standard library.

Run `python predict.py --example TP` or `python predict.py --input reading.json`.
The guard checks individual sensor ranges learned on training data. Passing it
is not proof of a physically plausible joint operating state.
"""
import argparse
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def validate_reading(reading, model):
    errors=[]
    if not isinstance(reading,dict):
        return ['Input must be a JSON object.']
    required=['Type']+model['sensors']
    extra=sorted(set(reading)-set(required))
    if extra: errors.append('Unexpected fields: '+', '.join(extra)+'. Supply only the six model inputs.')
    if reading.get('Type') not in ('L','M','H'):
        errors.append('Type must be L, M, or H.')
    for field in model['sensors']:
        value=reading.get(field)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
            errors.append(field+' must be a finite number.')
            continue
        lo=model['training_sensor_min'][field]
        hi=model['training_sensor_max'][field]
        if value<lo or value>hi:
            errors.append(f'{field} is outside the observed training range [{lo:g}, {hi:g}].')
    return errors


def predict_unchecked(reading, model):

    # Original preprocessing
    x = [
        (float(reading[c]) - model["means"][i])
        / model["sds"][i]
        for i, c in enumerate(model["sensors"])
    ]

    x += [
        float(reading["Type"] == t)
        for t in ("L", "M", "H")
    ]

    # Logistic Regression
    if "coefficients" in model:

        coefficients = model["coefficients"]

        z = coefficients[0] + sum(
            coefficient * feature
            for coefficient, feature
            in zip(coefficients[1:], x)
        )

        if z >= 0:
            return 1 / (1 + math.exp(-z))

        exp_z = math.exp(z)
        return exp_z / (1 + exp_z)

    # Original Decision Tree / Random Forest logic
    total = 0.0

    for root in model["trees"]:

        node = root

        while "l" in node:
            node = (
                node["l"]
                if x[node["f"]] <= node["t"]
                else node["r"]
            )

        total += node["p"]

    return total / len(model["trees"])


def score_reading(reading,model):
    errors=validate_reading(reading,model)
    if errors:
        return {'accepted':False,'errors':errors,'score':None,'benchmark_alert':None,'threshold':model['threshold']}
    score=predict_unchecked(reading,model)
    return {'accepted':True,'errors':[],'score':score,'benchmark_alert':bool(score>=model['threshold']),
            'threshold':model['threshold'],'scope':'Uncalibrated same-record synthetic benchmark score. The result does not establish machine safety, lead time, or a maintenance action.'}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Score one classroom sensor reading with the frozen forest.')
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--input',type=Path,help='JSON file containing the six input fields')
    group.add_argument('--example',choices=['TP','TN','FP','FN'],help='Replay a labelled heldout audit example')
    args=parser.parse_args()
    model=json.loads((ROOT/'results/model.json').read_text(encoding='utf-8'))
    if args.example:
        example=json.loads((ROOT/'results/evaluation.json').read_text(encoding='utf-8'))['examples'][args.example]
        print('Audit example',args.example,'UDI',example['UDI'],'source label',example['truth'])
        reading=example['input']
    else:
        reading=json.loads(args.input.read_text(encoding='utf-8'))
    print(json.dumps(score_reading(reading,model),indent=2,allow_nan=False))
