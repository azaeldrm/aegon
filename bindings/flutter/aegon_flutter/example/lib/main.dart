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
  final TextEditingController _modelPathController = TextEditingController();
  final TextEditingController _promptController = TextEditingController();
  final FocusNode _modelPathFocus = FocusNode();
  final FocusNode _promptFocus = FocusNode();

  AegonEngine? _engine;
  AegonModel? _model;
  AegonSession? _session;
  StreamSubscription<AegonTokenEvent>? _generationSub;

  bool _loading = false;
  bool _generating = false;
  String _status = 'Idle';
  String _output = '';

  bool get _isLoaded =>
      _session != null &&
      _model != null &&
      _engine != null &&
      !_session!.isClosed;

  @override
  void dispose() {
    _modelPathController.dispose();
    _promptController.dispose();
    _modelPathFocus.dispose();
    _promptFocus.dispose();
    unawaited(_closeAll());
    super.dispose();
  }

  Future<void> _closeAll() async {
    final StreamSubscription<AegonTokenEvent>? sub = _generationSub;
    _generationSub = null;
    await sub?.cancel();

    final AegonSession? session = _session;
    final AegonModel? model = _model;
    final AegonEngine? engine = _engine;
    _session = null;
    _model = null;
    _engine = null;

    try {
      await session?.close();
    } on Object catch (_) {}
    try {
      await model?.close();
    } on Object catch (_) {}
    try {
      await engine?.close();
    } on Object catch (_) {}
  }

  Future<void> _loadModel() async {
    final String path = _modelPathController.text.trim();
    if (path.isEmpty || _loading) {
      return;
    }
    setState(() {
      _loading = true;
      _status = 'Loading model...';
      _output = '';
    });

    await _closeAll();

    AegonEngine? engine;
    AegonModel? model;
    AegonSession? session;
    try {
      engine = await AegonFlutter.createEngine(AegonEngineOptions());
      model = await engine.loadModel(path);
      session = await model.createSession(AegonSessionOptions());
      if (!mounted) {
        await session.close();
        await model.close();
        await engine.close();
        return;
      }
      setState(() {
        _engine = engine;
        _model = model;
        _session = session;
        _loading = false;
        _status = 'Model loaded';
      });
    } on Object catch (error) {
      await session?.close();
      await model?.close();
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
    ], modelPath: _model?.path);

    setState(() {
      _generating = true;
      _status = 'Generating...';
      _output = '';
    });

    await session.reset();
    if (!mounted || session.isClosed) {
      return;
    }

    final StreamSubscription<AegonTokenEvent> sub = session
        .generate(prompt, maxNewTokens: 256)
        .listen(
          (AegonTokenEvent event) {
            if (!mounted) {
              return;
            }
            setState(() {
              _output += event.piece;
            });
          },
          onError: (Object error) {
            if (!mounted) {
              return;
            }
            setState(() {
              _generating = false;
              _generationSub = null;
              _status = 'Error: $error';
            });
          },
          onDone: () {
            if (!mounted) {
              return;
            }
            setState(() {
              _generating = false;
              _generationSub = null;
              if (_status == 'Generating...') {
                _status = 'Done';
              }
            });
          },
        );
    _generationSub = sub;
  }

  Future<void> _cancelGeneration() async {
    final StreamSubscription<AegonTokenEvent>? sub = _generationSub;
    _generationSub = null;
    await sub?.cancel();
    if (!mounted) {
      return;
    }
    setState(() {
      _generating = false;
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
              _field(
                fieldKey: const Key('modelPathField'),
                label: 'Model path (.aegon or .gguf)',
                controller: _modelPathController,
                focusNode: _modelPathFocus,
              ),
              const SizedBox(height: 12),
              Row(
                children: <Widget>[
                  Expanded(
                    child: _button(
                      buttonKey: const Key('loadButton'),
                      label: 'Load',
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
