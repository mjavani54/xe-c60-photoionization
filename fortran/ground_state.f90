!  ground_state <input file> <output folder>
!  Reads the namelists &system and &grid, writes levels.dat, potential.dat and ground_state.bin.
program ground_state_program
  use dirac_solver
  implicit none
  character(8) :: atom = 'Xe'
  character(400) :: fin, dir
  real(dp) :: holes = 0, cage_holes = 0, c = C0, r0 = 1e-6_dp, rmax = 40, a = 0.02_dp, b = 0.03_dp, tol = 1e-11_dp, mix = 0.35_dp
  logical :: cage = .false.
  integer :: maxit = 200, u, ios
  type(grid_t) :: gr
  type(system_t) :: s
  namelist /system/ atom, holes, cage, cage_holes, c
  namelist /grid/ r0, rmax, a, b
  namelist /scf_control/ tol, mix, maxit
  if (command_argument_count() < 2) stop 'usage: ground_state input.nml output_folder'
  call get_command_argument(1, fin); call get_command_argument(2, dir)
  open(newunit=u, file=fin, status='old')
  read(u, nml=system); rewind(u)
  read(u, nml=grid, iostat=ios); rewind(u)             ! these two groups are optional
  read(u, nml=scf_control, iostat=ios); close(u)
  call make_grid(gr, r0, rmax, a, b)
  call ground_state(s, gr, c, trim(atom), holes, cage, cage_holes, tol, maxit, mix)
  call write_state(s, dir)
  print '(a,i4,a,es9.2,a,f14.8)', 'iterations', s%its, '   last energy change', s%dE, '   electrons', sum(gr%w*s%rad)
end program
