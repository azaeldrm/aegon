import 'dart:typed_data';

import 'package:aegon_flutter/aegon_flutter.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('wire enums', () {
    test('AegonBackend exposes auto, cpu, hexagon, and vulkan', () {
      expect(
        AegonBackend.values.map((AegonBackend b) => b.wireName).toList(),
        <String>['auto', 'cpu', 'hexagon', 'vulkan'],
      );
      for (final AegonBackend backend in AegonBackend.values) {
        expect(AegonBackend.fromWireName(backend.wireName), backend);
      }
      expect(AegonBackend.fromWireName('bogus'), AegonBackend.auto);
      expect(AegonBackend.fromWireName(null), AegonBackend.auto);
    });

    test('AegonSpeculativeMode and AegonPackProfile round-trip wire names', () {
      expect(
        AegonSpeculativeMode.values
            .map((AegonSpeculativeMode m) => m.wireName)
            .toList(),
        <String>['default', 'on', 'off'],
      );
      for (final AegonSpeculativeMode mode in AegonSpeculativeMode.values) {
        expect(AegonSpeculativeMode.fromWireName(mode.wireName), mode);
      }
      expect(
        AegonSpeculativeMode.fromWireName('other'),
        AegonSpeculativeMode.defaultMode,
      );

      expect(
        AegonPackProfile.values
            .map((AegonPackProfile p) => p.wireName)
            .toList(),
        <String>['q4', 'q3_m', 'q3_s'],
      );
      for (final AegonPackProfile profile in AegonPackProfile.values) {
        expect(AegonPackProfile.fromWireName(profile.wireName), profile);
      }
      expect(AegonPackProfile.fromWireName('other'), AegonPackProfile.q3M);
    });

    test('AegonTrimLevel matches native integer trim levels', () {
      expect(
        AegonTrimLevel.values.map((AegonTrimLevel t) => t.value).toList(),
        <int>[10, 20, 40, 80],
      );
      expect(AegonTrimLevel.moderate.value, 10);
      expect(AegonTrimLevel.uiHidden.value, 20);
      expect(AegonTrimLevel.background.value, 40);
      expect(AegonTrimLevel.complete.value, 80);
      for (final AegonTrimLevel level in AegonTrimLevel.values) {
        expect(AegonTrimLevel.fromValue(level.value), level);
      }
      expect(AegonTrimLevel.fromValue(0), isNull);
      expect(AegonTrimLevel.fromValue(99), isNull);
    });
  });

  group('options validation', () {
    test(
      'AegonEngineOptions matches SDK defaults and rejects invalid values',
      () {
        final AegonEngineOptions defaults = AegonEngineOptions();
        expect(defaults.backend, AegonBackend.auto);
        expect(defaults.numThreads, 0);
        expect(defaults.maxContextLen, 0);
        expect(defaults.speculativeMode, AegonSpeculativeMode.defaultMode);
        expect(defaults.vkCachePath, isNull);

        expect(() => AegonEngineOptions(numThreads: -1), throwsArgumentError);
        expect(
          () => AegonEngineOptions(maxContextLen: -1),
          throwsArgumentError,
        );
      },
    );

    test(
      'AegonSessionOptions matches SDK defaults and rejects invalid values',
      () {
        final AegonSessionOptions defaults = AegonSessionOptions();
        expect(defaults.maxContextLen, 0);
        expect(defaults.temperature, 0.0);
        expect(defaults.topP, 0.95);
        expect(defaults.topK, 64);
        expect(defaults.seed, 0);
        expect(defaults.speculativeMode, AegonSpeculativeMode.defaultMode);

        expect(
          AegonSessionOptions(temperature: 0.0, topP: 0.0, topK: 0).topP,
          0.0,
        );
        expect(AegonSessionOptions(topP: 1.0).topP, 1.0);

        expect(
          () => AegonSessionOptions(maxContextLen: -1),
          throwsArgumentError,
        );
        expect(
          () => AegonSessionOptions(temperature: -0.1),
          throwsArgumentError,
        );
        expect(
          () => AegonSessionOptions(temperature: double.nan),
          throwsArgumentError,
        );
        expect(
          () => AegonSessionOptions(temperature: double.infinity),
          throwsArgumentError,
        );
        expect(() => AegonSessionOptions(topP: -0.01), throwsArgumentError);
        expect(() => AegonSessionOptions(topP: 1.01), throwsArgumentError);
        expect(
          () => AegonSessionOptions(topP: double.nan),
          throwsArgumentError,
        );
        expect(
          () => AegonSessionOptions(topP: double.infinity),
          throwsArgumentError,
        );
        expect(() => AegonSessionOptions(topK: -1), throwsArgumentError);
      },
    );
  });

  group('AegonImage validation', () {
    test('AegonImage.file validates uri and maxTokens', () {
      final AegonImage image = AegonImage.file(
        'content://media/external/images/media/42',
        maxTokens: 280,
      );
      expect(image.toMap(), <String, Object?>{
        'uri': 'content://media/external/images/media/42',
        'maxTokens': 280,
      });
      expect(() => AegonImage.file(''), throwsArgumentError);
      expect(() => AegonImage.file('   '), throwsArgumentError);
      expect(
        () => AegonImage.file('/a.png', maxTokens: -1),
        throwsArgumentError,
      );
    });

    test(
      'AegonImage.rgb enforces SDK dimension, stride, and buffer checks',
      () {
        final Uint8List packed = Uint8List(2 * 3 * 3);
        final AegonImage validPacked = AegonImage.rgb(
          packed,
          width: 2,
          height: 3,
        );
        expect(validPacked.toMap(), <String, Object?>{
          'rgb': packed,
          'width': 2,
          'height': 3,
          'stride': 0,
          'maxTokens': 0,
        });

        final Uint8List strided = Uint8List(8 * (3 - 1) + 2 * 3);
        final AegonImage validStrided = AegonImage.rgb(
          strided,
          width: 2,
          height: 3,
          stride: 8,
          maxTokens: 64,
        );
        expect(validStrided.toMap(), <String, Object?>{
          'rgb': strided,
          'width': 2,
          'height': 3,
          'stride': 8,
          'maxTokens': 64,
        });

        expect(
          () => AegonImage.rgb(Uint8List(12), width: 0, height: 2),
          throwsArgumentError,
        );
        expect(
          () => AegonImage.rgb(Uint8List(12), width: 2, height: 0),
          throwsArgumentError,
        );
        expect(
          () => AegonImage.rgb(Uint8List(12), width: 2, height: 2, stride: -1),
          throwsArgumentError,
        );
        expect(
          () => AegonImage.rgb(Uint8List(12), width: 2, height: 2, stride: 5),
          throwsArgumentError,
        );
        expect(
          () => AegonImage.rgb(Uint8List(2 * 3 * 3 - 1), width: 2, height: 3),
          throwsArgumentError,
        );
        expect(
          () => AegonImage.rgb(
            Uint8List(8 * 2 + 6 - 1),
            width: 2,
            height: 3,
            stride: 8,
          ),
          throwsArgumentError,
        );
        expect(
          () => AegonImage.rgb(packed, width: 2, height: 3, maxTokens: -1),
          throwsArgumentError,
        );
      },
    );
  });

  group('AegonStats computed rates', () {
    test('computes tokens per second and returns zero for non-positive ms', () {
      const AegonStats stats = AegonStats(
        activeBackend: AegonBackend.hexagon,
        prefillTokens: 128,
        prefillMs: 500.0,
        decodeTokens: 60,
        decodeMs: 2000.0,
        vtcmBytes: 8388608,
      );
      expect(stats.prefillTokensPerSec, closeTo(256.0, 1e-9));
      expect(stats.decodeTokensPerSec, closeTo(30.0, 1e-9));

      const AegonStats zero = AegonStats(
        activeBackend: AegonBackend.cpu,
        prefillTokens: 10,
        prefillMs: 0.0,
        decodeTokens: 10,
        decodeMs: -1.0,
        vtcmBytes: 0,
      );
      expect(zero.prefillTokensPerSec, 0.0);
      expect(zero.decodeTokensPerSec, 0.0);
    });
  });
}
