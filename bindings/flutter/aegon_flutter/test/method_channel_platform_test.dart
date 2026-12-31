import 'dart:async';
import 'dart:typed_data';

import 'package:aegon_flutter/aegon_flutter.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  const MethodChannel channel = MethodChannel(AegonChannelContract.channelName);
  late MethodChannelAegonPlatform platform;
  late List<MethodCall> calls;
  late Future<Object?> Function(MethodCall call) responder;

  setUp(() {
    calls = <MethodCall>[];
    responder = (MethodCall call) async => null;
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(channel, (MethodCall call) async {
          calls.add(call);
          return responder(call);
        });
    platform = MethodChannelAegonPlatform(channel: channel);
  });

  tearDown(() {
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(channel, null);
  });

  test('maps draft 6 load, generate, yield, resume, cancel, and close', () async {
    responder = (MethodCall call) async => switch (call.method) {
      AegonChannelContract.methodLoad => <String, Object?>{
        'engineId': 'eng_1',
        'route': 'npu',
        'model': <String, Object?>{
          'id': 'm1',
          'name': 'M1',
          'family': 'qwen35',
          'license': 'Apache-2.0',
          'memoryBytes': 1024,
          'maxContextLen': 4096,
          'vocabSize': 32000,
          'hasVision': false,
          'isMoE': false,
          'maxLoops': 1,
          'vtcmBytes': 8388608,
        },
      },
      AegonChannelContract.methodIsSupported => true,
      AegonChannelContract.methodGenerate => <String, Object?>{
        'job': 5,
        'route': 'gpu',
        'fellBack': true,
        'fallbackReason': 'npuFailed',
        'hardwareWaitMs': 2.0,
        'firstOutputMs': 4.0,
        'totalMs': 10.0,
        'stopped': false,
        'prefillTokens': 2,
        'prefillMs': 2.0,
        'decodeTokens': 3,
        'decodeMs': 8.0,
        'vtcmBytes': 0,
      },
      AegonChannelContract.methodYieldHardware => true,
      AegonChannelContract.methodIsHardwareYielded => true,
      AegonChannelContract.methodGetRoute => 'gpu',
      _ => null,
    };

    final AegonLoadResult loaded = await platform.load(
      '/m.aegon',
      AegonOptions(route: Route.auto, skipRoutes: const <Route>{Route.gpu}),
    );
    expect(loaded.engineId, 'eng_1');
    expect(loaded.route, Route.npu);
    expect(loaded.model.id, 'm1');
    final Map<Object?, Object?> loadArgs =
        calls.first.arguments as Map<Object?, Object?>;
    expect(loadArgs['skipRoutes'], <String>['gpu']);
    expect(await platform.isSupported(Route.npu), isTrue);

    final GenerateResult gen = await platform.generate(
      'eng_1',
      'r1',
      'hi',
      GenerateOptions(job: 5, maxNewTokens: 8),
    );
    expect(gen.job, 5);
    expect(gen.route, Route.gpu);
    expect(gen.fellBack, isTrue);
    expect(gen.fallbackReason, HardwareReason.npuFailed);

    expect(await platform.yieldHardware('eng_1', timeoutMs: 0), isTrue);
    expect(await platform.isHardwareYielded('eng_1'), isTrue);
    await platform.resumeHardware('eng_1');
    expect(await platform.getRoute('eng_1'), Route.gpu);
    await platform.cancel('eng_1', job: 5);
    await platform.close('eng_1');
  });

  test('dispatches hardware, log, and token events', () async {
    final List<AegonTokenEvent> tokens = <AegonTokenEvent>[];
    final List<AegonHardwareEventPayload> hw = <AegonHardwareEventPayload>[];
    final List<AegonLogEvent> logs = <AegonLogEvent>[];
    final StreamSubscription<AegonTokenEvent> s1 = platform.tokenEvents.listen(
      tokens.add,
    );
    final StreamSubscription<AegonHardwareEventPayload> s2 = platform
        .hardwareEvents
        .listen(hw.add);
    final StreamSubscription<AegonLogEvent> s3 = platform.logEvents.listen(
      logs.add,
    );

    const StandardMethodCodec codec = StandardMethodCodec();
    await TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .handlePlatformMessage(
          AegonChannelContract.channelName,
          codec.encodeMethodCall(
            const MethodCall(AegonChannelContract.eventToken, <String, Object?>{
              'requestId': 'r1',
              'tokenId': 7,
              'text': 'Hi',
            }),
          ),
          (ByteData? _) {},
        );
    await TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .handlePlatformMessage(
          AegonChannelContract.channelName,
          codec.encodeMethodCall(
            const MethodCall(
              AegonChannelContract.eventHardware,
              <String, Object?>{
                'engineId': 'eng_1',
                'type': 'npuDropped',
                'route': 'gpu',
                'reason': 'npuFailed',
                'waitedMs': 1.5,
                'job': 2,
              },
            ),
          ),
          (ByteData? _) {},
        );
    await TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .handlePlatformMessage(
          AegonChannelContract.channelName,
          codec.encodeMethodCall(
            const MethodCall(AegonChannelContract.eventLog, <String, Object?>{
              'level': 'warn',
              'message': 'diag',
            }),
          ),
          (ByteData? _) {},
        );

    expect(tokens.single.text, 'Hi');
    expect(hw.single.event.type, HardwareEventType.npuDropped);
    expect(hw.single.event.reason, HardwareReason.npuFailed);
    expect(logs.single.level, LogLevel.warn);

    await s1.cancel();
    await s2.cancel();
    await s3.cancel();
  });

  test('maps PlatformException codes and retryable details', () async {
    for (final ErrorKind kind in ErrorKind.values) {
      responder = (MethodCall _) async {
        throw PlatformException(
          code: kind.wireName,
          message: 'msg_${kind.name}',
          details: <String, Object?>{'retryable': kind.isRetryable},
        );
      };
      await expectLater(
        platform.load('/m.aegon', AegonOptions()),
        throwsA(
          isA<AegonException>()
              .having((AegonException e) => e.kind, 'kind', kind)
              .having(
                (AegonException e) => e.retryable,
                'retryable',
                kind.isRetryable,
              )
              .having(
                (AegonException e) => e.detail,
                'detail',
                'msg_${kind.name}',
              ),
        ),
      );
    }
  });
}
