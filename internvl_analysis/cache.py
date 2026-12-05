"""Read existing InternVL test-only or all-split caches without rewriting them."""
from pathlib import Path
from internvl_benchmark.store import read_json,digest

ALL_SPLITS_SCHEMA='internvl-lora-all-splits-v1'
LEGACY_FIELDS={'camera_order','complete','frame_sha256','index_sha256','model_identity',
               'native_parity','payload_sha256','preprocessing','shape','sources'}


def legacy_manifest(value):
    return 'schema' not in value and 'fingerprint' not in value and LEGACY_FIELDS.issubset(value)


def candidate_manifest(value):
    if not value.get('complete'):return False
    return value.get('schema')==ALL_SPLITS_SCHEMA or (legacy_manifest(value) and value.get('shape')==[189,6,256,2048])


def validate_analysis_cache(directory,*,model_identity):
    root=Path(directory);manifest=read_json(root/'manifest.json')
    if manifest.get('schema')==ALL_SPLITS_SCHEMA:
        from internvl_lora.cache import validate_cache
        return validate_cache(root,model_identity=model_identity)
    if legacy_manifest(manifest):
        from internvl_benchmark.config import MODEL_ID
        if model_identity.get('model_id')==MODEL_ID and manifest.get('shape')!=[189,6,256,2048]:
            raise ValueError('Legacy test cache must contain189 frames with native InternVL geometry')
        from internvl_benchmark.cache import validate_cache
        return validate_cache(root,model_identity=model_identity)
    raise ValueError('Unknown projected cache schema; expected native test-only or LoRA all-split cache. Do not edit the manifest fingerprint.')


def cache_identity(receipt):
    manifest=receipt['manifest']
    if manifest.get('schema')==ALL_SPLITS_SCHEMA:return manifest['fingerprint']
    if not legacy_manifest(manifest):raise ValueError('Unknown cache identity format')
    # The legacy producer never stored a manifest fingerprint. Record the exact
    # validated manifest bytes and payload/index hashes as measurement provenance;
    # do not add a synthetic fingerprint to the original manifest.
    return dict(format='internvl-test-projected-v1',manifest_sha256=digest(Path(receipt['path'])/'manifest.json'),
        payload_sha256=manifest['payload_sha256'],index_sha256=manifest['index_sha256'])
