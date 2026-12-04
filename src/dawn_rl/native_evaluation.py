"""Explicit native adapter for a frozen evaluation plan; check mode is offline.

The caller supplies the owned endpoint/config, bound device lifecycle command,
and a fresh conditions attestation. This module never discovers devices or
credentials, starts training, relaxes timing guards, or closes the user preview.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import threading

from .evaluation import (EnvironmentBinding, EvaluationError, canonical, digest,
                         file_identity, load_plan, read_json, run_evaluation)


def required_source_files():
    """Bind the complete local Python package, including worker dependencies."""
    root=Path(__file__).parent
    return sorted(root.rglob('*.py'))


def check_conditions(plan, path, *, now=None, maximum_age_seconds=900):
    receipt=read_json(path)
    expected={"schema_version","plan_sha256","evaluation_identity_sha256","observed_at_utc",
              "observer","observed_conditions","screenshots","receipt_sha256"}
    if not isinstance(receipt,dict) or set(receipt)!=expected or type(receipt["schema_version"]) is not int or receipt["schema_version"]!=1:
        raise ValueError("conditions receipt has invalid schema")
    if receipt['receipt_sha256'] != digest({k:v for k,v in receipt.items() if k!='receipt_sha256'}):
        raise EvaluationError("conditions receipt digest mismatch")
    if receipt['plan_sha256']!=plan['plan_sha256'] or receipt['evaluation_identity_sha256']!=digest(plan['identity']):
        raise EvaluationError("conditions receipt belongs to a different plan")
    if not isinstance(receipt['observer'],str) or not 1<=len(receipt['observer'])<=200:
        raise ValueError("receipt observer must identify the operator/integration")
    observed=receipt['observed_conditions']
    expected_conditions={k:plan['identity'][k] for k in ('course','vehicle','settings')}
    if canonical(observed)!=canonical(expected_conditions):
        raise EvaluationError("observed conditions do not match evaluation plan")
    observed_at=datetime.fromisoformat(receipt['observed_at_utc'])
    if observed_at.utcoffset() is None:
        raise ValueError("conditions receipt timestamp requires timezone")
    now=now or datetime.now(timezone.utc)
    age=(now-observed_at).total_seconds()
    if not 0<=age<=maximum_age_seconds:
        raise EvaluationError("conditions receipt is stale or in the future")
    screenshots=receipt['screenshots']
    if not isinstance(screenshots,list) or not 1<=len(screenshots)<=20:
        raise ValueError("receipt requires bounded local screenshot identities")
    for item in screenshots:
        if not isinstance(item,dict) or set(item)!={'path','sha256'} or file_identity(item['path'])!=item:
            raise EvaluationError("conditions screenshot changed")
        # Evidence must be image bytes, not an arbitrary text file named png.
        p=Path(item['path'])
        if p.stat().st_size>25*1024*1024:
            raise ValueError("condition screenshot exceeds 25 MiB")
        with p.open('rb') as stream:
            head=stream.read(12)
        if not (head.startswith(b'\x89PNG\r\n\x1a\n') or head.startswith(b'\xff\xd8\xff') or (head.startswith(b'RIFF') and head[8:12]==b'WEBP')):
            raise ValueError("conditions evidence is not a supported screenshot image")
        from PIL import Image
        try:
            with Image.open(p) as screenshot:
                screenshot.verify()
        except (OSError,ValueError,SyntaxError):
            raise ValueError("conditions screenshot is incomplete or invalid") from None
    return {"receipt":file_identity(path),"observed_at_utc":receipt['observed_at_utc'],
            "screenshot_count":len(screenshots),"attestation_only":True,
            "automatic_course_vehicle_detection":False}


def check_native_setup(plan_path, conditions_path, menu_command, *, now=None):
    from .live_cli import read_configuration, check_configuration
    plan=load_plan(plan_path,verify_files=True)
    declared={item['path']:item['sha256'] for item in plan['identity']['source_files']}
    for path in required_source_files():
        actual=file_identity(path)
        if declared.get(actual['path'])!=actual['sha256']:
            raise EvaluationError("native evaluation plan lacks required source identities")
    config_path=Path(plan['identity']['configuration']['path'])
    payload=read_configuration(config_path)
    report=check_configuration(payload)
    if file_identity(payload['race_calibration']) != plan['identity']['calibration']:
        raise EvaluationError("configured race calibration differs from evaluation identity")
    menu=Path(menu_command)
    if not menu.is_absolute() or not menu.is_file() or not os.access(menu,os.X_OK):
        raise ValueError("explicit bound menu command must be an absolute executable")
    conditions=check_conditions(plan,conditions_path,now=now)
    return plan,payload,{"scope":"offline_native_evaluation_setup","device_contacted":False,
                         "native_ready":False,"configuration_complete":report['configuration_complete'],
                         "distance_min_confidence":payload['reward'].get('min_confidence',.9),
                         "configuration_check":report,"conditions":conditions,
                         "menu_command":file_identity(menu),"plan_sha256":plan['plan_sha256']}


class _EvaluationEnvironment:
    def __init__(self,env):
        self.environment=env
    def __getattr__(self,name):
        return getattr(self.environment,name)
    def evaluation_diagnostics(self):
        from .live_cli import _environment_diagnostics,_transport_diagnostics
        return {"environment":_environment_diagnostics(self.environment),
                "transport":_transport_diagnostics(getattr(self.environment,'transport',None))}


def _private_options(authorization_file=None,tls_ca_file=None):
    options={}
    if authorization_file is not None:
        p=Path(authorization_file)
        if not p.is_file() or not 1<=p.stat().st_size<=16384:
            raise ValueError("private authorization metadata size is invalid")
        options['authorization']=p.read_text().strip()
        if not options['authorization']:
            raise ValueError("private authorization metadata is empty")
    if tls_ca_file is not None:
        p=Path(tls_ca_file)
        if not p.is_file() or not 1<=p.stat().st_size<=1024*1024:
            raise ValueError("TLS CA size is invalid")
        options['tls_root_certificates']=p.read_bytes()
    return options


def native_measurement_validation(measurements, *, terminal, timing):
    """One accepted action has no action interval; record that without inventing it.

    This exception preserves a real short terminal, but does not certify its
    unavailable cadence. Promotion still requires complete cadence evidence.
    Missing source/input-age evidence and any measured violation remain faults.
    """
    from .live_cli import validate_measurements
    failures=validate_measurements(measurements,min_transitions=1,timing=timing)
    short_terminal=terminal is True and type(measurements.get('transitions')) is int and measurements['transitions']==1
    unavailable=[key for key in ('scheduled_action_hz','action_interval_p95_ms')
                 if short_terminal and measurements.get(key) is None]
    one_action=type(measurements.get('transitions')) is int and measurements['transitions']==1
    if one_action and any(measurements.get(key) is not None
                          for key in ('scheduled_action_hz','action_interval_p95_ms')):
        failures.append('one accepted action cannot supply measured action cadence')
    failures=[failure for failure in failures
              if not any(failure.startswith(key+' ') for key in unavailable)]
    return {'passed':not failures,'cadence_estimable':not one_action and not unavailable,
            'unavailable':unavailable,'measurements':measurements}


def run_native_evaluation(plan_path,conditions_path,menu_command,output_dir,*,authorization_file=None,
                          tls_ca_file=None,stop_event=None,torch_threads=1):
    """Explicit run entry point. Merely importing/checking does not call it."""
    import torch
    from .emulator_stream import EmulatorStreamConfig,EmulatorStreamTransport
    from .hud_observations import HudCalibration
    from .live_env import LiveRaceEnv,LiveEnvConfig,RaceControls
    from .live_training import collect_rollout,CollectionError
    from .menu_controls import BoundDeviceMenus
    from .ppo import PPOTrainer
    from .race_vision import RaceCalibration,RaceVision,ProgressReward
    from .realtime import TimingConfig

    plan,payload,readiness=check_native_setup(plan_path,conditions_path,menu_command)
    if not readiness['configuration_complete']:
        raise EvaluationError("native evaluation configuration is incomplete")
    if type(torch_threads) is not int or not 1<=torch_threads<=64:
        raise ValueError("torch_threads must be in [1,64]")
    if Path(output_dir).exists():
        raise FileExistsError("evaluation output directory must be absent")
    private=_private_options(authorization_file,tls_ca_file)
    timing=TimingConfig(**payload['timing'])
    old_threads=torch.get_num_threads()
    torch.set_num_threads(torch_threads)

    def load_trainer(path):
        trainer=PPOTrainer.load_checkpoint(path,device='cpu',restore_rng=False)
        trainer.model.eval()
        # Warmup is local, deterministic, and precedes opening this attempt's
        # transport. It consumes no action sample or optimizer step.
        with torch.inference_mode():
            dtypes=getattr(trainer.model.config,'observation_dtypes',{})
            images={name:torch.zeros((1,*shape),dtype=dtypes.get(name,torch.uint8)) for name,shape in trainer.model.config.observation_shapes.items()}
            for _ in range(10):
                trainer.model.get_action_and_value(images,deterministic=True)
        return trainer

    def factory(attempt,candidate):
        if file_identity(menu_command)!=readiness['menu_command'] or file_identity(conditions_path)!=readiness['conditions']['receipt']:
            raise EvaluationError("bound lifecycle or condition receipt changed")
        # Freshness was established at run start. Later attempts recheck bytes
        # without pretending the initial attestation was newly observed.
        check_conditions(plan,conditions_path,now=datetime.fromisoformat(readiness['conditions']['observed_at_utc']))
        native=None
        def create_transport():
            transport=EmulatorStreamTransport(EmulatorStreamConfig(**payload['transport'],**private))
            try:
                return BoundDeviceMenus(transport,menu_command)
            except BaseException:
                transport.close()
                raise
        # Estimator initialization occurs before the stream is opened.
        visual_reward=None
        if 'visual_reward' in payload:
            from .visual_reward import VisualRewardConfig,VisualRewardShaper
            visual_reward=VisualRewardShaper(VisualRewardConfig(**payload['visual_reward']))
        try:
            native=create_transport()
            environment=LiveRaceEnv(native,RaceVision(RaceCalibration.load(payload['race_calibration'])),
                ProgressReward(**payload['reward']),HudCalibration(**payload['hud_calibration']),
                timing=timing,config=LiveEnvConfig(**payload['environment']),controls=RaceControls(**payload['controls']),
                transport_factory=create_transport,visual_reward=visual_reward,
                **({'trajectory_evidence_config':payload['trajectory_evidence']} if 'trajectory_evidence' in payload else {}))
            return EnvironmentBinding(_EvaluationEnvironment(environment),plan['identity'],environment_seed_applied=False)
        except BaseException:
            if native is not None:
                native.close()
            raise

    def collect(trainer,env,config,**kwargs):
        rollout=collect_rollout(trainer,env,config,**kwargs)
        measurements={**rollout.metrics,'transitions':rollout.batch.size}
        # This is per-race validation, not a 100-step startup canary. Do not
        # relabel a valid short game-over as mechanical merely for its length.
        evidence=native_measurement_validation(measurements,
            terminal=rollout.metrics.get('episode_complete'),timing=timing)
        if not evidence['passed']:
            exc=CollectionError('native evaluation measurements failed')
            exc.native_evaluation_validation=evidence
            exc.collection_failure={'phase':'post_halt','completed_partial_steps':rollout.batch.size,
                                    'termination_reason':rollout.metrics.get('termination_reason'),
                                    'halt_confirmed':True,'prior_error':None}
            raise exc
        rollout.metrics['native_evaluation_validation']=evidence
        return rollout
    try:
        return run_evaluation(plan,output_dir,factory,stop_event=stop_event,trainer_loader=load_trainer,
                              collector=collect,execution_type='native',execution_context={'native_setup':readiness,'torch_threads':torch_threads,
                                    'preview_policy':'user preview is not managed or closed by this evaluation',
                                    'conditions_attestation_limits':'Operator-observed initial conditions; no automatic vehicle/course recognition'})
    finally:
        torch.set_num_threads(old_threads)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('check','run'))
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--conditions',type=Path,required=True)
    p.add_argument('--menu-command',type=Path,required=True)
    p.add_argument('--output',type=Path)
    p.add_argument('--authorization-file',type=Path)
    p.add_argument('--tls-ca-file',type=Path)
    p.add_argument('--torch-threads',type=int,default=1)
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    if args.mode=='check':
        try:
            _,_,report=check_native_setup(args.plan,args.conditions,args.menu_command)
        except Exception:
            print(json.dumps({'valid':False,'device_contacted':False,'reason':'offline_setup_validation_failed'}))
            return 2
        print(json.dumps(report,indent=2,allow_nan=False))
        return 0 if report['configuration_complete'] else 2
    if args.output is None:
        parser().error('run requires a new --output directory')
    stop=threading.Event();handlers={}
    try:
        for sig in (signal.SIGINT,signal.SIGTERM):
            handlers[sig]=signal.signal(sig,lambda *_:stop.set())
        result=run_native_evaluation(args.plan,args.conditions,args.menu_command,args.output,
                    authorization_file=args.authorization_file,tls_ca_file=args.tls_ca_file,
                    stop_event=stop,torch_threads=args.torch_threads)
        print(json.dumps(result,indent=2,allow_nan=False))
        return 0 if result['schedule_complete'] else 2
    except Exception:
        print(json.dumps({'status':'failed','new_training':False,'reason':'native_evaluation_stopped',
                          'details':'Inspect immutable attempt evidence; private transport metadata is not printed.'}))
        return 1
    finally:
        for sig,handler in handlers.items():
            signal.signal(sig,handler)


if __name__=='__main__':
    raise SystemExit(main())
