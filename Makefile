########################################################################
####################### Makefile Template ##############################
########################################################################

# Compiler settings - Can be customized.
CC = g++
CXXFLAGS = -std=c++17 -Wall -I src/include/imgui/backends -I src/include -I src/include/imgui -I src
LDFLAGS = -L src/lib -lSDL3 -lgdi32 -limm32
GLSLC = glslc

# Makefile settings - Can be customized.
APPNAME = pr
SHADERDIR = shaders
EXT = .cpp
SRCDIR = src
OBJDIR = obj

############## Do not change anything from here downwards! #############
IMGUI_DIR = src/include/imgui

# All source files (main project + ImGui + backends)
SRC := $(wildcard $(SRCDIR)/*$(EXT))
SRC += $(IMGUI_DIR)/imgui.cpp \
       $(IMGUI_DIR)/imgui_demo.cpp \
       $(IMGUI_DIR)/imgui_draw.cpp \
       $(IMGUI_DIR)/imgui_tables.cpp \
       $(IMGUI_DIR)/imgui_widgets.cpp \
       $(IMGUI_DIR)/backends/imgui_impl_sdl3.cpp \
       $(IMGUI_DIR)/backends/imgui_impl_sdlgpu3.cpp

# Map every .cpp file to obj/%.o, preserving the directory structure
OBJ := $(patsubst %.cpp,$(OBJDIR)/%.o,$(SRC))

# Dependency files (kept flat, adjust if needed)
DEP = $(OBJ:$(OBJDIR)/%.o=$(OBJDIR)/%.d)

# UNIX-based OS variables & settings
RM = rm -f
DELOBJ = $(OBJ)
# Windows OS variables & settings
DEL = del
EXE = .exe
WDELOBJ = $(subst /,\,$(OBJ))

########################################################################
####################### Targets beginning here #########################
########################################################################

all: shaders $(APPNAME)

# Shader compilation — .glsl → .spv (auto-rebuilt when source changes)
.PHONY: shaders
shaders: $(SHADERDIR)/vert.spv $(SHADERDIR)/frag.spv \
         $(SHADERDIR)/sky_vert.spv $(SHADERDIR)/sky_frag.spv

$(SHADERDIR)/vert.spv: $(SHADERDIR)/vert.glsl
	$(GLSLC) -fshader-stage=vert $< -o $@

$(SHADERDIR)/frag.spv: $(SHADERDIR)/frag.glsl $(SHADERDIR)/atmos_common.glsl
	$(GLSLC) -fshader-stage=frag $< -o $@

$(SHADERDIR)/sky_vert.spv: $(SHADERDIR)/sky_vert.glsl
	$(GLSLC) -fshader-stage=vert $< -o $@

$(SHADERDIR)/sky_frag.spv: $(SHADERDIR)/sky_frag.glsl $(SHADERDIR)/atmos_common.glsl
	$(GLSLC) -fshader-stage=frag $< -o $@

# Builds the app
$(APPNAME): $(OBJ)
	$(CC) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

# Pattern rule for any .cpp file – creates output directory first
$(OBJDIR)/%.o: %.cpp
	@mkdir -p $(@D)
	$(CC) $(CXXFLAGS) -c $< -o $@

# Dependency generation (optional – adjust if you use it)
$(OBJDIR)/%.d: %.cpp
	@mkdir -p $(@D)
	@$(CC) $(CXXFLAGS) $< -MM -MT $(@:%.d=%.o) > $@

# Include dependency files if they exist
-include $(DEP)

################### Cleaning rules for Unix-based OS ###################
.PHONY: clean
clean:
	$(RM) $(DELOBJ) $(DEP) $(APPNAME) $(APPNAME)$(EXE) imagui

.PHONY: cleandep
cleandep:
	$(RM) $(DEP)

#################### Cleaning rules for Windows OS #####################
.PHONY: cleanw
cleanw:
	$(DEL) $(WDELOBJ) $(DEP) $(APPNAME)$(EXE)

.PHONY: cleandepw
cleandepw:
	$(DEL) $(DEP)