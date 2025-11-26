"""Small helper to attempt loading the saved model and print diagnostics.
Run this inside the activated venv and paste the output if errors persist.
"""
import os
import traceback
import sys
import json
import tensorflow as tf
from tensorflow import keras

import zipfile
import tarfile
import io

def try_load(path):
    print(f"\n--- Trying to load: {path} ---")
    try:
        model = keras.models.load_model(path, compile=False)
        print("Loaded successfully")
        try:
            print('\nModel inputs:')
            print(model.inputs)
            print('\nModel outputs:')
            print(model.outputs)
        except Exception:
            print('Could not print inputs/outputs')
        print('\nModel summary:')
        try:
            model.summary()
        except Exception:
            print('Could not print summary')
    except Exception as e:
        print('Error loading model:')
        traceback.print_exc()
        # Try to show file type / keys if it's an HDF5
        try:
            import h5py
            if path.endswith('.h5') and os.path.exists(path):
                print('\nHDF5 keys:')
                with h5py.File(path, 'r') as f:
                    def walk(g, indent=0):
                        for k in g.keys():
                            print('  ' * indent + str(k))
                            try:
                                walk(g[k], indent + 1)
                            except Exception:
                                pass
                    walk(f)
        except Exception:
            pass
        # Try to inspect .keras (zip/tar) archive if present
        try:
            if path.endswith('.keras') and os.path.exists(path):
                print('\nInspecting .keras archive contents:')
                # Try zip first
                try:
                    with zipfile.ZipFile(path, 'r') as z:
                        for info in z.infolist():
                            print(' -', info.filename)
                        # print relevant metadata files if present
                        for name in ['keras_metadata.json', 'metadata.json', 'config.json', 'model_config.json', 'model_config']:
                            if name in z.namelist():
                                print(f'\n--- {name} contents ---')
                                try:
                                    content = z.read(name)
                                    try:
                                        text = content.decode('utf-8')
                                        print(text[:4000])
                                    except Exception:
                                        text = None
                                        print('<could not decode content as utf-8>')
                                    # Also write extracted file to models/ for inspection
                                    try:
                                        out_path = os.path.join(os.path.dirname(path), name)
                                        with open(out_path, 'wb') as out_f:
                                            out_f.write(content)
                                        print(f"(wrote extracted file to: {out_path})")
                                    except Exception:
                                        pass
                                except Exception:
                                    print('<could not decode content>')
                                break
                except zipfile.BadZipFile:
                    # Try tar
                    try:
                        with tarfile.open(path, 'r') as t:
                            for m in t.getmembers():
                                print(' -', m.name)
                            for name in ['keras_metadata.json', 'metadata.json', 'config.json', 'model_config.json', 'model_config']:
                                try:
                                    member = t.getmember(name)
                                    f = t.extractfile(member)
                                    if f:
                                        content = f.read()
                                        try:
                                            text = content.decode('utf-8')
                                            print(f'\n--- {name} contents ---')
                                            print(text[:4000])
                                        except Exception:
                                            print('<could not decode content>')
                                        try:
                                            out_path = os.path.join(os.path.dirname(path), name)
                                            with open(out_path, 'wb') as out_f:
                                                out_f.write(content)
                                            print(f"(wrote extracted file to: {out_path})")
                                        except Exception:
                                            pass
                                        break
                                except KeyError:
                                    continue
                    except tarfile.ReadError:
                        print('Could not read .keras as zip or tar')
        except Exception:
            pass


if __name__ == '__main__':
    base = os.path.join(os.path.dirname(__file__), '..', '..')
    base = os.path.abspath(base)
    candidates = [
        os.path.join(base, 'models', 'best_model.keras'),
        os.path.join(base, 'models', 'best_model.h5'),
        os.path.join(base, 'models', 'plant_disease_model.h5'),
    ]
    found = False
    for p in candidates:
        if os.path.exists(p):
            found = True
            try_load(p)
            break
    if not found:
        print('No model file found in models/. Paths checked:')
        for p in candidates:
            print(' -', p)
