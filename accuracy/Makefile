#
# This Makefile shows some tricks useful when more than one target program has
# to be compiled and most of the rules are shared. Note, however, that for a
# single executable with single source file a simpler Makefile would work as
# well. Nevertheless, knowing these tricks will allow you to minimize repeated
# lines of code.
#

#
# Automatic variables in make:
#
# $@ -> the target
# $< -> first dependency
# $^ -> all dependencies
#

#
# Builtin functions in make:
#
# wildcard -> all files matching the pattern
# subst -> replace string
# $(VAR:suffix_a=suffix_b) -> replace suffix
# %-suffix_a: %suffix_b %suffix_c -> replace target suffix (suffix_a) with suffix_b and suffix_c to create the corresponding dependency
# @ -> hide the corresponding command when running the target
#

#
# Aliases
#

# Define V=1 for a more verbose compilation
ifndef V
        QUIET_CXX           = @echo '   ' CXX $@;
        QUIET_MKDIR         = @echo '   ' MKDIR $@;
        QUIET_RUN           = @echo '   ' RUN $@;
        QUIET_UNZIP         = @echo '   ' UNZIP $@;
        QUIET_WGET          = @echo '   ' WGET $@;
        QUIET_CLEAN         = @echo '   ' CLEAN $@;
endif

RM = rm -rf
SENTENCE ?= love
INPUT = ./data/$(SENTENCE).bin
LAYER ?= 0
ARCH ?= SMALL
SYS_OPT ?=

#
# Compile and Link Flags
# Keep the variable name as below. This allows make to automatically infer
# compiler and linker rules.
#

# Include folders for header files

# Compile flags
CXXFLAGS ?= -O3 -Wall -Werror -fmax-errors=5 -std=c++11
CXXFLAGS += $(INCDIR) -D$(ARCH) $(SYS_OPT)

# Link flags


# List of source files.
SRCS := bert.cpp

# In this Makefile each source produces a corresponding executable.
OBJS := $(SRCS:.cpp=)

# Find all headers for dependency (i.e. recompile if one header changes)
HDRS := $(wildcard ./*.h)

# The first target gets executed by default when typing simply make.
all: $(OBJS)

# Let mak know the suffix of source and object files (if any)
.SUFFIX: .c .cpp

# Compile
# The following rules are inferred by make. Overriding to add $(QUIET_CXX)
# Try removing the following target and you will still be able to compile!
.cpp:
	$(QUIET_CXX) $(CXX) $(CXXFLAGS) $< -o $@ $(LDLIBS) $(LDFLAGS)

# Add header files dependency
$(OBJS): $(HDRS)

# Create a target to clean from compiled objects
clean:
	$(QUIET_CLEAN) $(RM) $(OBJS) out_*_pvc.txt *.log

# Create a target to also clean from data and or results
distclean: clean
	$(QUIET_CLEAN) $(RM) models

accuracy:
	./accuracy_sys.sh

# Declare as .PHONY all targets that do not generate a file whose name matches
# the name of the target
.PHONY: all clean distclean

# Add a PHONY to get all data at once
data: $(INPUT)

.PHONY: data


#
# Set data dependencies for each target application
#

# Declare specific dependency for each target executable
bert-data: data


#
# Run
#

# Define list of targets by replacing the suffix
EXTRA_ARGS = $(filter-out $@,$(MAKECMDGOALS))
RUNS := $(SRCS:.cpp=-run)

# Declare multiple PHONY targets to run compiled programs % is used to add
# dependencies based on the target name.
$(RUNS): %-run : %-data %
	$(QUIET_RUN) LD_LIBRARY_PATH=$(LD_LIBRARY_PATH):$(OPENCV)/lib64 ./$(@:-run=) $(INPUT) $(LAYER) $(EXTRA_ARGS)

accuracy_sys_SMALL:
	./accuracy_sys.sh SMALL

accuracy_sys_MEDIUM:
	./accuracy_sys.sh MEDIUM

accuracy_sys_FAST:
	./accuracy_sys.sh FAST

.PHONY: $(RUNS) accuracy_comp_SMALL accuracy_comp_MEDIUM accuracy_comp_FAST accuracy_sys_SMALL accuracy_sys_MEDIUM accuracy_sys_FAST
.PHONY: love happy great thoughtful confident slow boring noisy cringe hollow

love happy great thoughtful confident slow boring noisy cringe hollow:
	@:
