import 'package:aegon_flutter/aegon_flutter.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('catalog', () {
    test('exposes models and published subset consistently', () {
      expect(aegonModels, isNotEmpty);
      expect(
        publishedModels,
        aegonModels.where((AegonModelSpec m) => m.published).toList(),
      );
      expect(publishedModels.every((AegonModelSpec m) => m.published), isTrue);
      for (final AegonModelSpec model in aegonModels) {
        expect(findModel(model.id), same(model));
        expect(
          AegonChatTemplate.fromName(model.family),
          isNot(AegonChatTemplate.auto),
        );
      }
      expect(findModel('does-not-exist'), isNull);
    });

    test('finds drafter metadata and capabilities on catalog entries', () {
      final AegonModelSpec? qwen = findModel('qwen3.5-4b');
      expect(qwen, isNotNull);
      expect(qwen!.hasVision, isTrue);
      expect(qwen.drafter, isNotNull);
      expect(qwen.drafter!.kind, 'qwen_mtp');
      expect(qwen.drafter!.files.length, 2);

      final AegonModelSpec? granite8b = findModel('granite-4.2-8b');
      expect(granite8b, isNotNull);
      expect(granite8b!.vulkanOnly, isTrue);
      expect(granite8b.drafter, isNull);
    });

    test(
      'recommendedModel matches TypeScript and Kotlin selection across RAM tiers',
      () {
        const int gib = 1024 * 1024 * 1024;
        expect(recommendedModel(0).id, 'lfm3-1.7b');
        expect(recommendedModel(4 * gib).id, 'lfm3-1.7b');
        expect(recommendedModel(6 * gib).id, 'lfm3-1.7b');
        expect(recommendedModel(8 * gib).id, 'qwen3.5-2b');
        expect(recommendedModel(12 * gib).id, 'qwen3.5-4b');
        expect(recommendedModel(16 * gib).id, 'gemma-4-e4b');
        expect(recommendedModel(24 * gib).id, 'gemma-4-e4b');

        expect(recommendedModel(0, hasHexagon: false).id, 'lfm3-1.7b');
        expect(recommendedModel(8 * gib, hasHexagon: false).id, 'qwen3.5-2b');
        expect(recommendedModel(12 * gib, hasHexagon: false).id, 'qwen3.5-4b');
        expect(recommendedModel(16 * gib, hasHexagon: false).id, 'gemma-4-e4b');

        for (int gb = 0; gb <= 32; gb += 2) {
          final AegonModelSpec hexModel = recommendedModel(gb * gib);
          expect(hexModel.published, isTrue);
          expect(hexModel.isMoE, isFalse);
          expect(hexModel.vulkanOnly, isFalse);

          final AegonModelSpec noHexModel = recommendedModel(
            gb * gib,
            hasHexagon: false,
          );
          expect(noHexModel.published, isTrue);
          expect(noHexModel.isMoE, isFalse);
        }
      },
    );
  });
}
