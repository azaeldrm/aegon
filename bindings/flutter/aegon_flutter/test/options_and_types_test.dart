import 'dart:typed_data';

import 'package:aegon_flutter/aegon_flutter.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('draft 6 contract enums and job ids', () {
    test('Route exposes auto, npu, gpu, cpu in order', () {
      expect(Route.values.map((Route r) => r.name).toList(), <String>[
        'auto',
        'npu',
        'gpu',
        'cpu',
      ]);
      for (final Route r in Route.values) {
        expect(Route.fromWireName(r.wireName), r);
      }
      expect(Route.fromWireName('bogus'), Route.auto);
    });

    test('ErrorKind matches contract order and retryable flags', () {
      expect(ErrorKind.values.map((ErrorKind k) => k.name).toList(), <String>[
        'invalidUse',
        'outOfMemory',
        'modelInvalid',
        'hardwareFailed',
        'npuBusy',
        'engineBusy',
        'cancelled',
        'timeout',
        'input',
        'inputTooLong',
        'permission',
        'internal',
      ]);
      for (final ErrorKind kind in ErrorKind.values) {
        expect(
          kind.isRetryable,
          kind == ErrorKind.npuBusy || kind == ErrorKind.engineBusy,
        );
        expect(ErrorKind.fromWireName(kind.wireName), kind);
      }
    });

    test('HardwareEventType, HardwareReason, and LogLevel match contract', () {
      expect(
        HardwareEventType.values.map((HardwareEventType e) => e.name).toList(),
        <String>[
          'yielded',
          'resumed',
          'waiting',
          'fellBack',
          'returned',
          'npuDropped',
        ],
      );
      expect(
        HardwareReason.values.map((HardwareReason r) => r.name).toList(),
        <String>['npuBusy', 'npuFailed', 'notSupported', 'appRequest'],
      );
      expect(HardwareReason.fromWireNameOrNull(null), isNull);
      expect(
        LogLevel.values.map((LogLevel l) => l.name).toList(),
        <String>['info', 'warn'],
      );
    });

    test('nextJob starts at 1 and increments', () {
      expect(aegonCurrentJob, 0);
      expect(Aegon.currentJob, 0);
      final int first = nextJob();
      final int second = nextJob();
      expect(first, greaterThanOrEqualTo(1));
      expect(second, first + 1);
    });

    test('AegonOptions and GenerateOptions validate inputs', () {
      final AegonOptions opts = AegonOptions();
      expect(opts.route, Route.auto);
      expect(opts.threads, 0);
      expect(opts.lowPriority, isTrue);
      expect(opts.npuWaitMs, 2000);
      expect(opts.skipRoutes, isEmpty);
      expect(
        AegonOptions(skipRoutes: const <Route>{Route.gpu}),
        AegonOptions(skipRoutes: const <Route>{Route.gpu}),
      );
      expect(
        AegonOptions(skipRoutes: const <Route>{Route.gpu}),
        isNot(AegonOptions(skipRoutes: const <Route>{Route.cpu})),
      );
      expect(() => AegonOptions(threads: -1), throwsArgumentError);
      expect(() => AegonOptions(npuWaitMs: -1), throwsArgumentError);
      expect(() => AegonOptions(maxContextLen: -1), throwsArgumentError);
      expect(() => AegonOptions(moeTopK: -1), throwsArgumentError);

      final GenerateOptions gen = GenerateOptions();
      expect(gen.job, greaterThanOrEqualTo(1));
      expect(() => GenerateOptions(job: -1), throwsArgumentError);
      expect(() => GenerateOptions(maxNewTokens: -1), throwsArgumentError);
      expect(() => GenerateOptions(temperature: -0.1), throwsArgumentError);
      expect(() => GenerateOptions(topP: 1.5), throwsArgumentError);
      expect(() => GenerateOptions(topK: -1), throwsArgumentError);
    });

    test('AegonImage validates file and rgb inputs', () {
      expect(() => AegonImage.file(''), throwsArgumentError);
      expect(
        () => AegonImage.rgb(Uint8List(4), width: 2, height: 2),
        throwsArgumentError,
      );
      final Uint8List valid = Uint8List(12);
      expect(AegonImage.rgb(valid, width: 2, height: 2).maxTokens, 0);
    });

    test('AegonStats computes tokens per second', () {
      const AegonStats stats = AegonStats(
        route: Route.npu,
        prefillTokens: 128,
        prefillMs: 500.0,
        decodeTokens: 60,
        decodeMs: 2000.0,
        vtcmBytes: 8388608,
      );
      expect(stats.prefillTokensPerSec, closeTo(256.0, 1e-9));
      expect(stats.decodeTokensPerSec, closeTo(30.0, 1e-9));
    });
  });
}
