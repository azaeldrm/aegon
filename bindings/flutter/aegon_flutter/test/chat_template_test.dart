import 'dart:convert';
import 'dart:io';

import 'package:aegon_flutter/aegon_flutter.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('detectChatTemplate', () {
    test('matches Kotlin and TypeScript path detection rules', () {
      expect(
        detectChatTemplate('gemma-4-E2B-it-Q4_K_M.gguf'),
        AegonChatTemplate.gemma4,
      );
      expect(
        detectChatTemplate('/data/models/Gemma-4-E4B-q3_m.aegon'),
        AegonChatTemplate.gemma4,
      );
      expect(
        detectChatTemplate('Qwen4-35B-A3B-Q2_G32.aegon'),
        AegonChatTemplate.qwen4,
      );
      expect(detectChatTemplate('qwen-4-moe.gguf'), AegonChatTemplate.qwen4);
      expect(detectChatTemplate('qwen_4_test.gguf'), AegonChatTemplate.qwen4);
      expect(
        detectChatTemplate('Qwen3.5-2B-Q4_K_M.gguf'),
        AegonChatTemplate.qwen35,
      );
      expect(
        detectChatTemplate('qwen3_5-4b-q3_m.aegon'),
        AegonChatTemplate.qwen35,
      );
      expect(
        detectChatTemplate('Qwen2.5-3B-Instruct.gguf'),
        AegonChatTemplate.qwen35,
      );
      expect(detectChatTemplate('LFM3-1.7B-q4.aegon'), AegonChatTemplate.lfm3);
      expect(detectChatTemplate('lfm-3-1.7b.aegon'), AegonChatTemplate.lfm3);
      expect(detectChatTemplate('lfm_3_test.aegon'), AegonChatTemplate.lfm3);
      expect(
        detectChatTemplate('MiniCPM5-2B-q4.aegon'),
        AegonChatTemplate.minicpm5,
      );
      expect(detectChatTemplate('minicpm-5.aegon'), AegonChatTemplate.minicpm5);
      expect(detectChatTemplate('minicpm_5.aegon'), AegonChatTemplate.minicpm5);
      expect(detectChatTemplate('minicpm-v.aegon'), AegonChatTemplate.minicpm5);
      expect(
        detectChatTemplate('granite-4.2-3b-q4.aegon'),
        AegonChatTemplate.granite4,
      );
      expect(
        detectChatTemplate('granite-4.2-8b-q4.aegon'),
        AegonChatTemplate.granite4,
      );
      expect(
        detectChatTemplate('nemotron-dory2-4b-q4.aegon'),
        AegonChatTemplate.dory2,
      );
      expect(detectChatTemplate('dory-2-4b.aegon'), AegonChatTemplate.dory2);
      expect(detectChatTemplate('dory_2_4b.aegon'), AegonChatTemplate.dory2);
      expect(
        detectChatTemplate('Llama-3.2-3B-Instruct-Q4_K_M.gguf'),
        AegonChatTemplate.chatml,
      );
      expect(detectChatTemplate(null), AegonChatTemplate.chatml);
      expect(detectChatTemplate(''), AegonChatTemplate.chatml);
    });

    test('fromName resolves known families and falls back to auto', () {
      for (final AegonChatTemplate family in AegonChatTemplate.values) {
        expect(AegonChatTemplate.fromName(family.name), family);
      }
      expect(AegonChatTemplate.fromName('unknown'), AegonChatTemplate.auto);
      expect(AegonChatTemplate.fromName(null), AegonChatTemplate.auto);
    });
  });

  group('formatChatMessages', () {
    test('formats Gemma 4 conversations with official upstream rules', () {
      const List<AegonChatMessage> messages = <AegonChatMessage>[
        AegonChatMessage.system('Be concise.'),
        AegonChatMessage.user('Hi'),
        AegonChatMessage.assistant('Hello!'),
        AegonChatMessage.user('How are you?'),
      ];
      const String expected =
          '<|turn>system\nBe concise.<turn|>\n'
          '<|turn>user\nHi<turn|>\n'
          '<|turn>model\nHello!<turn|>\n'
          '<|turn>user\nHow are you?<turn|>\n'
          '<|turn>model\n';
      expect(
        formatChatMessages(messages, template: AegonChatTemplate.gemma4),
        expected,
      );
      expect(
        formatChatMessages(
          const <AegonChatMessage>[AegonChatMessage.user('Ping')],
          template: AegonChatTemplate.gemma4,
          enableThinking: true,
        ),
        '<|turn>system\n<|think|>\n<turn|>\n'
        '<|turn>user\nPing<turn|>\n<|turn>model\n',
      );
      expect(
        formatChatMessages(const <AegonChatMessage>[
          AegonChatMessage.user('Ping'),
        ], modelPath: '/files/models/gemma-4-E2B-it-q3_m.aegon'),
        '<|turn>user\nPing<turn|>\n<|turn>model\n',
      );
    });

    test('formats Qwen3.5 and Qwen4 with thinking off and on', () {
      const List<AegonChatMessage> qwen35Messages = <AegonChatMessage>[
        AegonChatMessage.system('You are helpful.'),
        AegonChatMessage.user('What is 2+2?'),
      ];
      expect(
        formatChatMessages(qwen35Messages, modelPath: 'Qwen3.5-2B-Q4_K_M.gguf'),
        '<|im_start|>system\nYou are helpful.<|im_end|>\n'
        '<|im_start|>user\nWhat is 2+2?<|im_end|>\n'
        '<|im_start|>assistant\n<think>\n\n</think>\n\n',
      );
      expect(
        formatChatMessages(
          qwen35Messages,
          template: AegonChatTemplate.qwen35,
          enableThinking: true,
        ),
        '<|im_start|>system\nYou are helpful.<|im_end|>\n'
        '<|im_start|>user\nWhat is 2+2?<|im_end|>\n'
        '<|im_start|>assistant\n<think>\n',
      );

      const List<AegonChatMessage> qwen4Messages = <AegonChatMessage>[
        AegonChatMessage.user('Hello'),
        AegonChatMessage.assistant('Hi there'),
        AegonChatMessage.user('Explain MoE'),
      ];
      expect(
        formatChatMessages(
          qwen4Messages,
          modelPath: 'Qwen4-35B-A3B-Q2_G32.aegon',
        ),
        '<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n'
        '<|im_start|>user\nHello<|im_end|>\n'
        '<|im_start|>assistant\n<think></think>Hi there<|im_end|>\n'
        '<|im_start|>user\nExplain MoE<|im_end|>\n'
        '<|im_start|>assistant\n<think></think>',
      );
      expect(
        formatChatMessages(
          qwen4Messages,
          template: AegonChatTemplate.qwen4,
          enableThinking: true,
        ),
        '<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n'
        '<|im_start|>user\nHello<|im_end|>\n'
        '<|im_start|>assistant\n<think></think>Hi there<|im_end|>\n'
        '<|im_start|>user\nExplain MoE<|im_end|>\n'
        '<|im_start|>assistant\n<think>',
      );
    });

    test(
      'formats LFM3, MiniCPM5, Granite 4, and ChatML with thinking flags',
      () {
        const List<AegonChatMessage> msgs = <AegonChatMessage>[
          AegonChatMessage.user('Hello'),
        ];
        expect(
          formatChatMessages(msgs, modelPath: 'LFM3-1.7B-q4.aegon'),
          '<|startoftext|><|im_start|>user\nHello<|im_end|>\n'
          '<|im_start|>assistant\n<think></think>',
        );
        expect(
          formatChatMessages(
            msgs,
            modelPath: 'LFM3-1.7B-q4.aegon',
            enableThinking: true,
          ),
          '<|startoftext|><|im_start|>user\nHello<|im_end|>\n'
          '<|im_start|>assistant\n<think>',
        );
        expect(
          formatChatMessages(msgs, modelPath: 'MiniCPM5-2B-q4.aegon'),
          '<|im_start|>user\nHello<|im_end|>\n'
          '<|im_start|>assistant\n<think>\n\n</think>\n\n',
        );
        expect(
          formatChatMessages(
            msgs,
            modelPath: 'MiniCPM5-2B-q4.aegon',
            enableThinking: true,
          ),
          '<|im_start|>user\nHello<|im_end|>\n'
          '<|im_start|>assistant\n<think>\n',
        );
        expect(
          formatChatMessages(msgs, modelPath: 'granite-4.2-8b-q4.aegon'),
          '<|im_start|>system\n<|im_end|>\n'
          '<|im_start|>user\nHello<|im_end|>\n'
          '<|im_start|>assistant\n<think></think>',
        );
        expect(
          formatChatMessages(
            msgs,
            template: AegonChatTemplate.granite4,
            enableThinking: true,
          ),
          '<|im_start|>system\n<|im_end|>\n'
          '<|im_start|>user\nHello<|im_end|>\n'
          '<|im_start|>assistant\n<think>\n',
        );
        expect(
          formatChatMessages(const <AegonChatMessage>[
            AegonChatMessage.system('Stay brief.'),
            AegonChatMessage.user('Ping'),
          ], template: AegonChatTemplate.chatml),
          '<|im_start|>system\nStay brief.<|im_end|>\n'
          '<|im_start|>user\nPing<|im_end|>\n'
          '<|im_start|>assistant\n',
        );
        expect(
          formatChatMessages(
            const <AegonChatMessage>[AegonChatMessage.user('Ping')],
            template: AegonChatTemplate.chatml,
            enableThinking: true,
          ),
          '<|im_start|>user\nPing<|im_end|>\n<|im_start|>assistant\n',
        );
      },
    );

    test('formats Dory2 single-turn, multi-turn, and edge cases', () {
      expect(
        formatChatMessages(const <AegonChatMessage>[
          AegonChatMessage.user('Hello'),
        ], template: AegonChatTemplate.dory2),
        '<|im_start|>system\n<|im_end|>\n'
        '<|im_start|>user\nHello<|im_end|>\n'
        '<|im_start|>assistant\n<think></think>',
      );
      expect(
        formatChatMessages(
          const <AegonChatMessage>[AegonChatMessage.user('Hello')],
          template: AegonChatTemplate.dory2,
          enableThinking: true,
        ),
        '<|im_start|>system\n<|im_end|>\n'
        '<|im_start|>user\nHello<|im_end|>\n'
        '<|im_start|>assistant\n<think>\n',
      );
      expect(
        formatChatMessages(const <AegonChatMessage>[
          AegonChatMessage.system('Be brief.'),
          AegonChatMessage.user('Hello'),
        ], template: AegonChatTemplate.dory2),
        '<|im_start|>system\nBe brief.<|im_end|>\n'
        '<|im_start|>user\nHello<|im_end|>\n'
        '<|im_start|>assistant\n<think></think>',
      );
      expect(
        formatChatMessages(
          const <AegonChatMessage>[
            AegonChatMessage.system('Math.'),
            AegonChatMessage.user('2+2?'),
            AegonChatMessage.assistant('<think>\n2 plus 2 is 4.\n</think>\n4'),
            AegonChatMessage.user('And +1?'),
          ],
          template: AegonChatTemplate.dory2,
          enableThinking: true,
        ),
        '<|im_start|>system\nMath.<|im_end|>\n'
        '<|im_start|>user\n2+2?<|im_end|>\n'
        '<|im_start|>assistant\n<think></think>\n4<|im_end|>\n'
        '<|im_start|>user\nAnd +1?<|im_end|>\n'
        '<|im_start|>assistant\n<think>\n',
      );
      expect(
        formatChatMessages(const <AegonChatMessage>[
          AegonChatMessage.user('Hi'),
          AegonChatMessage.assistant('Hello!'),
          AegonChatMessage.user('How are you?'),
        ], template: AegonChatTemplate.dory2),
        '<|im_start|>system\n<|im_end|>\n'
        '<|im_start|>user\nHi<|im_end|>\n'
        '<|im_start|>assistant\n<think></think>Hello!<|im_end|>\n'
        '<|im_start|>user\nHow are you?<|im_end|>\n'
        '<|im_start|>assistant\n<think></think>',
      );
      expect(
        formatChatMessages(const <AegonChatMessage>[
          AegonChatMessage.user('Q1'),
          AegonChatMessage.assistant(' <think>old</think> A1 '),
          AegonChatMessage.user('Q2'),
          AegonChatMessage.assistant(' <think>keep</think> A2 '),
        ], template: AegonChatTemplate.dory2),
        '<|im_start|>system\n<|im_end|>\n'
        '<|im_start|>user\nQ1<|im_end|>\n'
        '<|im_start|>assistant\n<think></think> A1<|im_end|>\n'
        '<|im_start|>user\nQ2<|im_end|>\n'
        '<|im_start|>assistant\n<think>keep</think> A2<|im_end|>\n'
        '<|im_start|>assistant\n<think></think>',
      );
      expect(
        formatChatMessages(const <AegonChatMessage>[
          AegonChatMessage.user('Q1'),
          AegonChatMessage.assistant(
            '<think>a</think>mid<think>b</think>final  ',
          ),
          AegonChatMessage.user('Q2'),
        ], template: AegonChatTemplate.dory2),
        '<|im_start|>system\n<|im_end|>\n'
        '<|im_start|>user\nQ1<|im_end|>\n'
        '<|im_start|>assistant\n<think></think>final<|im_end|>\n'
        '<|im_start|>user\nQ2<|im_end|>\n'
        '<|im_start|>assistant\n<think></think>',
      );
      expect(
        formatChatMessages(const <AegonChatMessage>[
          AegonChatMessage.user('Q1'),
          AegonChatMessage.assistant('  <think>unclosed  '),
          AegonChatMessage.user('Q2'),
        ], template: AegonChatTemplate.dory2),
        '<|im_start|>system\n<|im_end|>\n'
        '<|im_start|>user\nQ1<|im_end|>\n'
        '<|im_start|>assistant\n<think>unclosed<|im_end|>\n'
        '<|im_start|>user\nQ2<|im_end|>\n'
        '<|im_start|>assistant\n<think></think>',
      );
      expect(
        formatChatMessages(const <AegonChatMessage>[
          AegonChatMessage.user('Q1'),
          AegonChatMessage.system('Mid'),
          AegonChatMessage.user('Q2'),
        ], template: AegonChatTemplate.dory2),
        '<|im_start|>system\n<|im_end|>\n'
        '<|im_start|>user\nQ1<|im_end|>\n'
        '<|im_start|>system\nMid<|im_end|>\n'
        '<|im_start|>user\nQ2<|im_end|>\n'
        '<|im_start|>assistant\n<think></think>',
      );
      expect(
        formatChatMessages(
          const <AegonChatMessage>[],
          template: AegonChatTemplate.dory2,
        ),
        '<|im_start|>system\n<|im_end|>\n<|im_start|>assistant\n<think></think>',
      );
      expect(
        formatChatMessages(const <AegonChatMessage>[
          AegonChatMessage.user('Q1'),
          AegonChatMessage.assistant('\u00A0<think>x</think>ok\uFEFF'),
          AegonChatMessage.user('Q2'),
        ], template: AegonChatTemplate.dory2),
        '<|im_start|>system\n<|im_end|>\n'
        '<|im_start|>user\nQ1<|im_end|>\n'
        '<|im_start|>assistant\n<think></think>ok\uFEFF<|im_end|>\n'
        '<|im_start|>user\nQ2<|im_end|>\n'
        '<|im_start|>assistant\n<think></think>',
      );
      expect(
        formatChatMessages(const <AegonChatMessage>[
          AegonChatMessage.user('Q1'),
          AegonChatMessage.assistant('\u0085<think>x</think>ok\u0085'),
          AegonChatMessage.user('Q2'),
        ], template: AegonChatTemplate.dory2),
        '<|im_start|>system\n<|im_end|>\n'
        '<|im_start|>user\nQ1<|im_end|>\n'
        '<|im_start|>assistant\n<think></think>ok<|im_end|>\n'
        '<|im_start|>user\nQ2<|im_end|>\n'
        '<|im_start|>assistant\n<think></think>',
      );
    });

    test('places image markers before user text and strips markers everywhere', () {
      const List<AegonChatMessage> gemmaMessages = <AegonChatMessage>[
        AegonChatMessage.system('Ignore $aegonImageMarker here.'),
        AegonChatMessage.user('Compare $aegonImageMarker these', imageCount: 2),
        AegonChatMessage.assistant('Done $aegonImageMarker.'),
        AegonChatMessage.user('Plain $aegonImageMarker follow up'),
      ];
      expect(
        formatChatMessages(gemmaMessages, template: AegonChatTemplate.gemma4),
        '<|turn>system\nIgnore  here.<turn|>\n'
        '<|turn>user\n$aegonImageMarker${aegonImageMarker}Compare  these<turn|>\n'
        '<|turn>model\nDone .<turn|>\n'
        '<|turn>user\nPlain  follow up<turn|>\n'
        '<|turn>model\n',
      );

      expect(
        formatIncrementalChatTurn(
          'Look at ${aegonImageMarker}this',
          template: AegonChatTemplate.qwen35,
          imageCount: 1,
        ),
        '<|im_end|>\n<|im_start|>user\n${aegonImageMarker}Look at this<|im_end|>\n'
        '<|im_start|>assistant\n<think>\n\n</think>\n\n',
      );
      expect(
        formatIncrementalChatTurn(
          'No image $aegonImageMarker allowed',
          template: AegonChatTemplate.gemma4,
        ),
        '<turn|>\n<|turn>user\nNo image  allowed<turn|>\n<|turn>model\n',
      );
      expect(
        formatIncrementalChatTurn('Next', modelPath: 'granite-4.2-3b-q4.aegon'),
        '<|im_end|>\n<|im_start|>user\nNext<|im_end|>\n<|im_start|>assistant\n<think></think>',
      );
      expect(
        formatIncrementalChatTurn('Next', template: AegonChatTemplate.dory2),
        '<|im_end|>\n<|im_start|>user\nNext<|im_end|>\n<|im_start|>assistant\n<think></think>',
      );
      expect(
        () => formatIncrementalChatTurn('Bad', imageCount: -1),
        throwsArgumentError,
      );
    });

    test('matches every shared vector in chat_template_vectors.json', () {
      final File vectorsFile = File(
        '../../../android/aegon-sdk/aegon-android/src/test/resources/'
        'chat_template_vectors.json',
      );
      expect(vectorsFile.existsSync(), isTrue);
      final List<dynamic> vectors =
          jsonDecode(vectorsFile.readAsStringSync()) as List<dynamic>;
      expect(vectors, isNotEmpty);

      for (final dynamic raw in vectors) {
        final Map<String, dynamic> entry = raw as Map<String, dynamic>;
        final String name = entry['name'] as String;
        final AegonChatTemplate template = AegonChatTemplate.fromName(
          entry['template'] as String,
        );
        final List<dynamic> rawMessages = entry['messages'] as List<dynamic>;
        final List<AegonChatMessage> messages = <AegonChatMessage>[
          for (final dynamic msg in rawMessages)
            AegonChatMessage(
              role: AegonChatRole.values.byName(
                (msg as Map<String, dynamic>)['role'] as String,
              ),
              content: msg['content'] as String,
            ),
        ];
        final bool enableThinking = entry['enableThinking'] as bool;
        final bool addGenerationPrompt = entry['addGenerationPrompt'] as bool;
        final String expected = entry['expected'] as String;

        expect(
          formatChatMessages(
            messages,
            template: template,
            enableThinking: enableThinking,
            addGenerationPrompt: addGenerationPrompt,
          ),
          expected,
          reason: name,
        );
      }
    });

    test('matches every shared vector in chat_followup_vectors.json', () {
      final File vectorsFile = File(
        '../../../android/aegon-sdk/aegon-android/src/test/resources/'
        'chat_followup_vectors.json',
      );
      expect(vectorsFile.existsSync(), isTrue);
      final List<dynamic> vectors =
          jsonDecode(vectorsFile.readAsStringSync()) as List<dynamic>;
      expect(vectors, isNotEmpty);

      for (final dynamic raw in vectors) {
        final Map<String, dynamic> entry = raw as Map<String, dynamic>;
        final String name = entry['name'] as String;
        final AegonChatTemplate template = AegonChatTemplate.fromName(
          entry['template'] as String,
        );
        final bool enableThinking = entry['enableThinking'] as bool;
        final String userMessage = entry['userMessage'] as String;
        final String expected = entry['expected'] as String;

        expect(
          formatIncrementalChatTurn(
            userMessage,
            template: template,
            enableThinking: enableThinking,
          ),
          expected,
          reason: name,
        );
      }
    });

    test('picks template from model spec family and respects overrides', () {
      final AegonModelSpec gemma = findModel('gemma-4-e2b')!;
      final AegonModelSpec qwen = findModel('qwen3.5-2b')!;
      const List<AegonChatMessage> msgs = <AegonChatMessage>[
        AegonChatMessage.user('Hi'),
      ];

      expect(
        formatChatMessages(msgs, model: gemma),
        '<|turn>user\nHi<turn|>\n<|turn>model\n',
      );
      expect(
        formatChatMessages(msgs, model: gemma, addGenerationPrompt: false),
        '<|turn>user\nHi<turn|>\n',
      );
      expect(
        formatChatMessages(msgs, model: qwen),
        formatChatMessages(msgs, template: AegonChatTemplate.qwen35),
      );
      expect(
        formatChatMessages(msgs, model: qwen, addGenerationPrompt: false),
        formatChatMessages(
          msgs,
          template: AegonChatTemplate.qwen35,
          addGenerationPrompt: false,
        ),
      );
      expect(
        formatChatMessages(
          msgs,
          model: qwen,
          template: AegonChatTemplate.gemma4,
        ),
        '<|turn>user\nHi<turn|>\n<|turn>model\n',
      );
    });
  });
}
