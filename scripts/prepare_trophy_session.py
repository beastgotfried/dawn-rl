"""Check a stopped Trophy Truck session without opening an input channel."""
import argparse
import json
from pathlib import Path

from dawn_rl.emulator_proto import Image, ImageFormat, RGB888, SERVICE
from dawn_rl.emulator_stream import EmulatorStreamConfig, FrameDecoder
from dawn_rl.live_cli import read_configuration
from dawn_rl.race_vision import RaceCalibration, RaceVision


PROFILE = Path('configs/hcr-live-10hz-trophy-truck-1711.json')


def session_profile(profile, messages):
    vision = RaceVision(RaceCalibration.load(profile['race_calibration']))
    messages = iter(messages)
    first = next(messages, None)
    if first is None:
        raise ValueError('empty orientation probe')
    rotation = first.format.rotation.rotation
    if rotation not in (0, 1):
        raise ValueError('unverified source rotation')
    transport = dict(profile['transport'], expected_rotation=rotation, rotate_quarter_turns=1 - rotation)
    decoder = FrameDecoder(EmulatorStreamConfig(**transport))
    previous = None
    for index in range(3):
        message = first if index == 0 else next(messages, None)
        if message is None or message.seq != first.seq + index:
            raise ValueError('expected three consecutive frames')
        frame = decoder.decode(message)
        if index and frame.captured_at - prior_capture > profile['timing']['max_history_gap_seconds']:
            raise ValueError('source gap during orientation probe')
        prior_capture = frame.captured_at
        if frame.received_at - frame.captured_at >= profile['timing']['max_frame_age_seconds']:
            raise ValueError('stale orientation probe')
        reading = vision.analyze(frame.pixels)
        state = (reading.state, reading.terminal_reason)
        if reading.state not in {'menu', 'paused', 'terminal', 'bonus'} or reading.state_confidence < 0.9:
            raise ValueError('expected a calibrated stopped screen')
        if previous is not None and state != previous:
            raise ValueError('screen changed during orientation probe')
        previous = state
    return dict(profile, transport=transport)


def main():
    import grpc

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=PROFILE,
                        help='Trophy Truck profile to adapt, including the GRU or memory profile')
    parser.add_argument('--authorization-file', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    profile = read_configuration(args.config)
    if args.authorization_file.stat().st_size > 16384:
        parser.error('authorization file exceeds 16 KiB')
    cfg = EmulatorStreamConfig(**profile['transport'], authorization=args.authorization_file.read_text().strip())
    # The emulator fits the image inside the request. A square avoids clipping either orientation.
    request = ImageFormat(format=RGB888, width=cfg.width, height=cfg.width, display=cfg.display)
    with grpc.insecure_channel(cfg.endpoint) as channel:
        stream = channel.unary_stream(SERVICE + 'streamScreenshot',
                                      request_serializer=ImageFormat.SerializeToString,
                                      response_deserializer=Image.FromString)
        try:
            messages = stream(request, timeout=3, metadata=(('authorization', cfg.authorization),))
            result = session_profile(profile, messages)
        except grpc.RpcError as error:
            parser.error(f'orientation probe failed: {error.code().name}')
        except ValueError as error:
            parser.error(str(error))
    try:
        with args.output.open('x') as output:
            json.dump(result, output, indent=2)
            output.write('\n')
    except FileExistsError:
        parser.error('session profile already exists; choose a new output path')
    print(f"Verified rotation {result['transport']['expected_rotation']}. Session profile: {args.output}")


if __name__ == '__main__':
    main()
