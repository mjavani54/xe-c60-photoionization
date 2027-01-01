FC ?= gfortran
FFLAGS ?= -O3 -march=native -fopenmp -ffree-line-length-none
all: ground_state photoionization
dirac_solver.o: dirac_solver.f90
	$(FC) $(FFLAGS) -c $<
response.o: response.f90 dirac_solver.o
	$(FC) $(FFLAGS) -c $<
ground_state: ground_state.f90 dirac_solver.o
	$(FC) $(FFLAGS) -o $@ $^
photoionization: photoionization.f90 dirac_solver.o response.o
	$(FC) $(FFLAGS) -o $@ $^
clean:
	rm -f *.o *.mod ground_state photoionization
.PHONY: all clean
