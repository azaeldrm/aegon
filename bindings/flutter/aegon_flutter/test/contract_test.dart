import 'dart:io';

import 'package:aegon_flutter/aegon_flutter.dart';
import 'package:flutter_test/flutter_test.dart';

String _camelToUpperSnake(String name) => name
    .replaceAllMapped(
      RegExp(r'([a-z0-9])([A-Z])'),
      (Match m) => '${m.group(1)}_${m.group(2)}',
    )
    .toUpperCase();

Map<String, String> _parseDartContract(String source) {
  final RegExp pattern = RegExp(
    r"static\s+const\s+String\s+([a-z][A-Za-z0-9]*)\s*=\s*'([^']+)'\s*;",
  );
  final Map<String, String> values = <String, String>{};
  for (final RegExpMatch match in pattern.allMatches(source)) {
    final String key = _camelToUpperSnake(match.group(1)!);
    final String value = match.group(2)!;
    expect(values.containsKey(key), isFalse, reason: 'duplicate Dart $key');
    values[key] = value;
  }
  return values;
}

Map<String, String> _parseKotlinContract(String source) {
  final RegExp pattern = RegExp(
    r'const\s+val\s+([A-Z][A-Z0-9_]*)\s*=\s*"([^"]+)"',
  );
  final Map<String, String> values = <String, String>{};
  for (final RegExpMatch match in pattern.allMatches(source)) {
    final String name = match.group(1)!;
    final String value = match.group(2)!;
    expect(values.containsKey(name), isFalse, reason: 'duplicate Kotlin $name');
    values[name] = value;
  }
  return values;
}

void main() {
  test('Dart AegonChannelContract matches Kotlin AegonContract one to one', () {
    final File dartFile = File('lib/src/channel_contract.dart');
    final File kotlinFile = File(
      'android/src/main/kotlin/dev/aegoninfer/aegon/flutter/AegonContract.kt',
    );
    expect(dartFile.existsSync(), isTrue);
    expect(kotlinFile.existsSync(), isTrue);

    final Map<String, String> dartEntries = _parseDartContract(
      dartFile.readAsStringSync(),
    );
    final Map<String, String> kotlinEntries = _parseKotlinContract(
      kotlinFile.readAsStringSync(),
    );

    expect(dartEntries, isNotEmpty);
    expect(dartEntries.keys.toSet(), kotlinEntries.keys.toSet());
    expect(dartEntries, equals(kotlinEntries));

    final Set<String> contractErrors = <String>{
      for (final MapEntry<String, String> entry in dartEntries.entries)
        if (entry.key.startsWith('ERROR_')) entry.value,
    };
    final Set<String> enumErrors = AegonErrorCode.values
        .map((AegonErrorCode c) => c.wireName)
        .toSet();
    expect(enumErrors, equals(contractErrors));
  });
}
