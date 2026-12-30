// All command aliases pass their original argv[0] through to the shared dispatcher.
int lfFeaturiseToolMain(int argc, char** argv);

int main(int argc, char** argv) {
  return lfFeaturiseToolMain(argc, argv);
}
