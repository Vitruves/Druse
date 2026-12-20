# Druse build entry points. See Docs/Installation.md for the full build-from-source guide.
#
#   make            build the C++ core, generate the Xcode project, build the app (Release)
#   make help       list every target

CONFIG      ?= Release
VERBOSE     ?= 0
DERIVED     := build
APP         := $(DERIVED)/Build/Products/$(CONFIG)/Druse.app
JOBS        ?= $(shell sysctl -n hw.ncpu)
CORE_BUILD  := CppCore/build
BUILD_LOG   := $(DERIVED)/build.log
PROGRESS    := python3 scripts/build_progress.py --log "$(BUILD_LOG)"
XCODEBUILD  := xcodebuild -project Druse.xcodeproj -scheme Druse -configuration $(CONFIG) -derivedDataPath $(DERIVED) -skipMacroValidation

# Progress bar spans adapt automatically to the requested target.
CMAKE_RANGE ?= 0:8
CORE_RANGE  ?= 0:25
CORE_FINISH ?=
PROJ_RANGE  ?= 25:30
PROJ_FINISH ?=
APP_RANGE   ?= 30:100
APP_FINISH  ?= --finish --done-label "Druse ($(CONFIG)) ready"
DMG_RANGE   ?= 85:100
DMG_FINISH  ?= --finish --done-label "DMG ready in $(DERIVED)/"

ifeq ($(MAKECMDGOALS),core)
  CMAKE_RANGE := 0:15
  CORE_RANGE  := 15:100
  CORE_FINISH := --finish --done-label "C++ core ready"
else ifeq ($(MAKECMDGOALS),project)
  PROJ_RANGE  := 0:100
  PROJ_FINISH := --finish --done-label "Xcode project ready"
else ifeq ($(MAKECMDGOALS),dmg)
  CMAKE_RANGE := 0:6
  CORE_RANGE  := 6:20
  PROJ_RANGE  := 20:25
  APP_RANGE   := 25:85
  APP_FINISH  :=
else ifeq ($(MAKECMDGOALS),test)
  CMAKE_RANGE := 0:10
  CORE_RANGE  := 10:70
  PROJ_RANGE  := 70:100
  PROJ_FINISH := --finish --done-label "Ready to run tests"
endif

.DEFAULT_GOAL := all
.PHONY: all help deps core project app run headless eval test dmg version bump clean clean-core clean-all

all: app ## Build everything (core, Xcode project, app)

help: ## List targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z_-]+:.*## / {printf "  \033[1m%-12s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@echo ""
	@echo "  Variables: CONFIG=$(CONFIG) (Release|Debug)  VERBOSE=$(VERBOSE) (0|1)  JOBS=$(JOBS)  SCRIPT=file.druse  CMD=\"cmd; cmd\"  V=X.Y.Z-beta"

deps: ## Install Homebrew dependencies
	brew install rdkit boost eigen xcodegen

$(CORE_BUILD)/CMakeCache.txt:
ifeq ($(VERBOSE),1)
	cmake -S CppCore -B $(CORE_BUILD) -DCMAKE_BUILD_TYPE=Release
else
	@$(PROGRESS) --phase cmake --range $(CMAKE_RANGE) \
		--label "Configuring C++ core..." -- \
		cmake -S CppCore -B $(CORE_BUILD) -DCMAKE_BUILD_TYPE=Release
endif

core: $(CORE_BUILD)/CMakeCache.txt ## Build the C++ core (first run also builds OpenMM, several minutes)
ifeq ($(VERBOSE),1)
	cmake --build $(CORE_BUILD) -j$(JOBS)
else
	@$(PROGRESS) --phase core --range $(CORE_RANGE) $(CORE_FINISH) \
		--label "Building C++ core..." -- \
		cmake --build $(CORE_BUILD) -j$(JOBS)
endif

project: ## Generate Druse.xcodeproj with XcodeGen (skipped when project.yml and sources are unchanged)
ifeq ($(VERBOSE),1)
	xcodegen generate --use-cache
else
	@$(PROGRESS) --phase project --range $(PROJ_RANGE) $(PROJ_FINISH) \
		--label "Generating Xcode project..." -- \
		xcodegen generate --use-cache
endif

app: core project ## Build Druse.app into build/Build/Products/<CONFIG>
ifeq ($(VERBOSE),1)
	$(XCODEBUILD) build
else
	@$(PROGRESS) --phase app --range $(APP_RANGE) $(APP_FINISH) \
		--label "Building Druse ($(CONFIG))..." -- \
		$(XCODEBUILD) build
endif
	@touch "$(APP)"

run: app ## Build and launch the app
	@open "$(APP)"

headless: app ## Run a DruseScript file without a window: make headless SCRIPT=file.druse
	@test -n "$(SCRIPT)" || { echo "usage: make headless SCRIPT=file.druse" >&2; exit 2; }
	@"$(APP)/Contents/MacOS/Druse" --headless "$(SCRIPT)"

eval: app ## Run DruseScript commands without a window: make eval CMD="cmd; cmd"
	@test -n "$(CMD)" || { echo "usage: make eval CMD=\"command; command\"" >&2; exit 2; }
	@"$(APP)/Contents/MacOS/Druse" --headless --eval "$(CMD)"

test: core project ## Run the unit tests (opens a GUI window)
	xcodebuild -project Druse.xcodeproj -scheme Druse -derivedDataPath $(DERIVED) -only-testing:DruseTests test

dmg: ## Build a Release app and package a portable DMG into build/
ifeq ($(VERBOSE),1)
	$(MAKE) app CONFIG=Release VERBOSE=1
	./scripts/bundle_dmg.sh "$(DERIVED)/Build/Products/Release/Druse.app"
else
	@$(MAKE) --no-print-directory app CONFIG=Release CORE_RANGE=6:20 PROJ_RANGE=20:25 APP_RANGE=25:85 APP_FINISH=
	@$(PROGRESS) --phase dmg --range $(DMG_RANGE) $(DMG_FINISH) \
		--label "Packaging portable DMG..." -- \
		./scripts/bundle_dmg.sh "$(DERIVED)/Build/Products/Release/Druse.app"
endif

version: ## Sync README.md and project.yml from VERSION
	./update_readme_version.sh
	xcodegen generate

bump: ## Bump the version: make bump V=X.Y.Z-beta
	./update_readme_version.sh --version $(V)
	xcodegen generate

clean: ## Remove the app build products (keeps the C++ core)
	rm -rf $(DERIVED)

clean-core: ## Remove the C++ core build (next build reconfigures and rebuilds OpenMM)
	rm -rf $(CORE_BUILD)

clean-all: clean clean-core ## Remove all build products
