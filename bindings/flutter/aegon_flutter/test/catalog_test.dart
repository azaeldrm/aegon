import 'package:aegon_flutter/aegon_flutter.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('catalog', () {
    test('exposes models and published subset consistently', () {
      expect(aegonModels.length, 12);
      expect(aegonModels, isNotEmpty);
      expect(
        publishedModels,
        aegonModels.where((AegonModelSpec m) => m.published).toList(),
      );
      expect(publishedModels.every((AegonModelSpec m) => m.published), isTrue);
      for (final AegonModelSpec model in aegonModels) {
        expect(findModel(model.id), same(model));
        expect(model.repo.endsWith('-${model.tier}-aegon'), isTrue);
        expect(model.fileName.endsWith('-${model.tier}.aegon'), isTrue);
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

      final AegonModelSpec? dory2 = findModel('nemotron-dory2.0-4b');
      expect(dory2, isNotNull);
      expect(dory2!.quant, 'q4');
      expect(dory2.archId, 5);
      expect(dory2.supportsLoops, isTrue);
      expect(dory2.isMoE, isFalse);

      final AegonModelSpec? graniteM = findModel('granite-4.2-8b-m');
      expect(graniteM, isNotNull);
      expect(graniteM!.quant, 'fitq');
      expect(graniteM.tier, 'M');
      expect(graniteM.repo, 'AegonInfer/Granite-4.2-8B-M-aegon');
      expect(graniteM.fileName, 'Granite-4.2-8B-M.aegon');
      expect(graniteM.vulkanOnly, isFalse);

      final AegonModelSpec? qwen4M = findModel('qwen4-35b-a3b-m');
      expect(qwen4M, isNotNull);
      expect(qwen4M!.quant, 'fitq');
      expect(qwen4M.tier, 'M');
      expect(qwen4M.repo, 'AegonInfer/Qwen4-35B-A3B-M-aegon');
      expect(qwen4M.fileName, 'Qwen4-35B-A3B-M.aegon');
      expect(qwen4M.isMoE, isTrue);

      final AegonModelSpec? qwen4 = findModel('qwen4-35b-a3b');
      expect(qwen4, isNotNull);
      expect(qwen4!.quant, 'fitq');
      expect(qwen4.tier, 'L');
      expect(qwen4.repo, 'AegonInfer/Qwen4-35B-A3B-L-aegon');
      expect(qwen4.fileName, 'Qwen4-35B-A3B-L.aegon');
      expect(qwen4.archId, 3);
      expect(qwen4.isMoE, isTrue);
      expect(qwen4.supportsLoops, isFalse);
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
