import 'dart:async';

import 'package:aegon_flutter/aegon_flutter.dart';
import 'package:flutter/widgets.dart';

void main() {
  runApp(const AegonExampleApp());
}

class AegonExampleApp extends StatelessWidget {
  const AegonExampleApp({super.key});

  @override
  Widget build(BuildContext context) {
    return WidgetsApp(
      title: 'Aegon Flutter Example',
      color: const Color(0xFF0F172A),
      home: const AegonDemoPage(),
      pageRouteBuilder: <T>(RouteSettings settings, WidgetBuilder builder) {
        return PageRouteBuilder<T>(
          settings: settings,
          pageBuilder:
              (
                BuildContext context,
                Animation<double> animation,
                Animation<double> secondaryAnimation,
              ) => builder(context),
        );
      },
    );
  }
}

class AegonDemoPage extends StatefulWidget {
  const AegonDemoPage({super.key});

  @override
  State<AegonDemoPage> createState() => _AegonDemoPageState();
}

class _AegonDemoPageState extends State<AegonDemoPage> {
  final TextEditingController _promptController = TextEditingController();
  final FocusNode _promptFocus = FocusNode();

  Aegon? _engine;
  AegonSession? _session;
  AegonModelSpec? _spec;
  AegonDownloadTask? _downloadTask;
  StreamSubscription<AegonDownloadProgressEvent>? _downloadSub;

  bool _loading = false;
  bool _generating = false;
  int _activeJob = Aegon.currentJob;
  String _status = 'Idle';
  String _output = '';

  bool get _isLoaded =>
      _session != null && _engine != null && !_session!.isClosed;

  @override
  void dispose() {
    _promptController.dispose();
    _promptFocus.dispose();
    unawaited(_closeAll());
    super.dispose();
  }

  Future<void> _closeAll() async {
    final StreamSubscription<AegonDownloadProgressEvent>? dlSub = _downloadSub;
    _downloadSub = null;
    await dlSub?.cancel();

    final AegonDownloadTask? dlTask = _downloadTask;
    _downloadTask = null;
    await dlTask?.cancel();

    final AegonSession? session = _session;
    final Aegon? engine = _engine;
    _session = null;
    _engine = null;
    _spec = null;
    _activeJob = Aegon.currentJob;

    try {
      await session?.close();
    } on Object catch (_) {}
    try {
      await engine?.close();
    } on Object catch (_) {}
  }

  Future<void> _loadModel() async {
    if (_loading) {
      return;
    }
    setState(() {
      _loading = true;
      _status = 'Selecting recommended model...';
      _output = '';
    });

    await _closeAll();

    Aegon? engine;
    AegonSession? session;
    try {
      final AegonModelSpec spec = await AegonFlutter.recommendedModel();
      if (!mounted) {
        return;
      }
      setState(() {
        _status = 'Downloading ${spec.name}...';
      });
      final AegonDownloadTask task = AegonFlutter.downloadModel(spec);
      _downloadTask = task;
      _downloadSub = task.progress.listen((AegonDownloadProgressEvent event) {
        if (!mounted) {
          return;
        }
        final int pct = (event.fraction * 100).round();
        setState(() {
          _status = '${event.phase.wireName} ${event.fileName}: $pct%';
        });
      });
      final AegonDownloadedModel downloaded = await task.done;
      unawaited(_downloadSub?.cancel());
      _downloadSub = null;
      _downloadTask = null;
      if (!mounted) {
        return;
      }

      setState(() {
        _status = 'Loading ${spec.name}...';
      });
      engine = await Aegon.load(downloaded.modelPath, AegonOptions());
      session = await engine.createSession(
        AegonSessionOptions(maxContextLen: spec.defaultMaxCtx),
      );
      if (downloaded.drafterDir != null) {
        await session.setDraftModel(downloaded.drafterDir);
      }
      if (!mounted) {
        await session.close();
        await engine.close();
        return;
      }
      setState(() {
        _engine = engine;
        _session = session;
        _spec = spec;
        _loading = false;
        _status = 'Model loaded: ${spec.name}';
      });
    } on Object catch (error) {
      await _downloadSub?.cancel();
      _downloadSub = null;
      _downloadTask = null;
      await session?.close();
      await engine?.close();
      if (!mounted) {
        return;
      }
      setState(() {
        _loading = false;
        _status = 'Load failed: $error';
      });
    }
  }

  Future<void> _unloadModel() async {
    await _closeAll();
    if (!mounted) {
      return;
    }
    setState(() {
      _generating = false;
      _status = 'Closed';
    });
  }

  Future<void> _sendPrompt() async {
    final AegonSession? session = _session;
    final String userText = _promptController.text.trim();
    if (session == null ||
        session.isClosed ||
        userText.isEmpty ||
        _generating) {
      return;
    }

    final String prompt = formatChatMessages(<AegonChatMessage>[
      AegonChatMessage.user(userText),
    ], model: _spec);
    final int job = nextJob();

    setState(() {
      _generating = true;
      _activeJob = job;
      _status = 'Generating...';
      _output = '';
    });

    await session.reset();
    if (!mounted || session.isClosed) {
      return;
    }

    try {
      final GenerateResult result = await session.generate(
        prompt,
        options: GenerateOptions(job: job, maxNewTokens: 256),
        listener: (int tokenId, String text) {
          if (!mounted || !_generating) {
            return false;
          }
          setState(() {
            _output += text;
          });
          return true;
        },
      );
      if (!mounted) {
        return;
      }
      setState(() {
        _generating = false;
        _activeJob = Aegon.currentJob;
        if (_status == 'Generating...') {
          _status = result.stopped ? 'Cancelled' : 'Done';
        }
      });
    } on AegonException catch (error) {
      if (!mounted) {
        return;
      }
      setState(() {
        _generating = false;
        _activeJob = Aegon.currentJob;
        _status = error.kind == ErrorKind.cancelled
            ? 'Cancelled'
            : 'Error: $error';
      });
    } on Object catch (error) {
      if (!mounted) {
        return;
      }
      setState(() {
        _generating = false;
        _activeJob = Aegon.currentJob;
        _status = 'Error: $error';
      });
    }
  }

  Future<void> _cancelGeneration() async {
    final Aegon? engine = _engine;
    final int job = _activeJob;
    if (engine != null) {
      await engine.cancel(job: job);
    }
    if (!mounted) {
      return;
    }
    setState(() {
      _generating = false;
      _activeJob = Aegon.currentJob;
      _status = 'Cancelled';
    });
  }

  Widget _field({
    required Key fieldKey,
    required String label,
    required TextEditingController controller,
    required FocusNode focusNode,
  }) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Text(
          label,
          style: const TextStyle(color: Color(0xFFCBD5E1), fontSize: 13),
        ),
        const SizedBox(height: 6),
        Container(
          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
          decoration: BoxDecoration(
            color: const Color(0xFF1E293B),
            borderRadius: BorderRadius.circular(8),
            border: Border.all(color: const Color(0xFF475569)),
          ),
          child: EditableText(
            key: fieldKey,
            controller: controller,
            focusNode: focusNode,
            style: const TextStyle(color: Color(0xFFF8FAFC), fontSize: 15),
            cursorColor: const Color(0xFF38BDF8),
            backgroundCursorColor: const Color(0xFF475569),
          ),
        ),
      ],
    );
  }

  Widget _button({
    required Key buttonKey,
    required String label,
    required VoidCallback? onTap,
    Color activeColor = const Color(0xFF0D9488),
  }) {
    return GestureDetector(
      key: buttonKey,
      onTap: onTap,
      child: Container(
        alignment: Alignment.center,
        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
        decoration: BoxDecoration(
          color: onTap != null ? activeColor : const Color(0xFF475569),
          borderRadius: BorderRadius.circular(8),
        ),
        child: Text(
          label,
          style: const TextStyle(
            color: Color(0xFFFFFFFF),
            fontSize: 15,
            fontWeight: FontWeight.w600,
          ),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Container(
      color: const Color(0xFF0F172A),
      child: SafeArea(
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              const Text(
                'Aegon Flutter Example',
                style: TextStyle(
                  color: Color(0xFFFFFFFF),
                  fontSize: 20,
                  fontWeight: FontWeight.bold,
                ),
              ),
              const SizedBox(height: 12),
              Row(
                children: <Widget>[
                  Expanded(
                    child: _button(
                      buttonKey: const Key('loadButton'),
                      label: 'Download & Load',
                      onTap: _loading ? null : _loadModel,
                    ),
                  ),
                  const SizedBox(width: 8),
                  Expanded(
                    child: _button(
                      buttonKey: const Key('unloadButton'),
                      label: 'Close',
                      onTap: _isLoaded ? _unloadModel : null,
                      activeColor: const Color(0xFF334155),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 12),
              _field(
                fieldKey: const Key('promptField'),
                label: 'Prompt',
                controller: _promptController,
                focusNode: _promptFocus,
              ),
              const SizedBox(height: 12),
              Row(
                children: <Widget>[
                  Expanded(
                    child: _button(
                      buttonKey: const Key('sendButton'),
                      label: 'Send',
                      onTap: _isLoaded && !_generating ? _sendPrompt : null,
                    ),
                  ),
                  const SizedBox(width: 8),
                  Expanded(
                    child: _button(
                      buttonKey: const Key('cancelButton'),
                      label: 'Cancel',
                      onTap: _generating ? _cancelGeneration : null,
                      activeColor: const Color(0xFFDC2626),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 12),
              Text(
                _status,
                key: const Key('statusText'),
                style: const TextStyle(color: Color(0xFF94A3B8), fontSize: 14),
              ),
              const SizedBox(height: 12),
              Expanded(
                child: Container(
                  padding: const EdgeInsets.all(12),
                  decoration: BoxDecoration(
                    color: const Color(0xFF1E293B),
                    borderRadius: BorderRadius.circular(8),
                    border: Border.all(color: const Color(0xFF334155)),
                  ),
                  child: SingleChildScrollView(
                    child: Text(
                      _output,
                      key: const Key('outputText'),
                      style: const TextStyle(
                        color: Color(0xFFF8FAFC),
                        fontSize: 15,
                      ),
                    ),
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
