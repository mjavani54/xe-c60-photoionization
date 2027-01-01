!  photoionization <input file> <folder holding ground_state.bin>
!  Reads the namelist &photo, writes cross_sections.dat to the same folder.
program photoionization_program
  use response
  implicit none
  character(400) :: fin, dir
  character(8) :: shells(12) = ''
  real(dp) :: emin = 14, emax = 60, de = 1, eta_ev = 0.1_dp, ecut = 45, rlow = 1e-3_dp
  integer :: dec = 2, u, i, j, ne, nsh, id(12)
  type(system_t) :: s
  type(response_t) :: rs
  real(dp), allocatable :: out(:,:)
  complex(dp), allocatable :: phi(:)
  real(dp) :: om, sig(2), beta(2)
  namelist /photo/ emin, emax, de, eta_ev, ecut, rlow, dec, shells
  if (command_argument_count() < 2) stop 'usage: photoionization input.nml folder'
  call get_command_argument(1, fin); call get_command_argument(2, dir)
  open(newunit=u, file=fin, status='old'); read(u, nml=photo); close(u)
  call read_state(s, dir); call init_response(s, rs, dec, rlow, ecut, eta_ev/HA)
  nsh = 0
  do j = 1, 12
     do i = 1, s%ns
        if (shells(j) /= '' .and. s%sh(i)%name == shells(j)) then
           nsh = nsh+1; id(nsh) = i
        end if
     end do
  end do
  ne = int((emax-emin)/de+1e-6_dp)+1; allocate(out(3+4*nsh,ne))
  !$omp parallel do private(phi,om,j,sig,beta) schedule(dynamic)
  do i = 1, ne
     allocate(phi(rs%np)); om = (emin+(i-1)*de)/HA; out(1,i) = emin+(i-1)*de
     call field(s, rs, om, phi, out(2,i), out(3,i))
     do j = 1, nsh
        call partial(s, rs, id(j), om, phi, sig, beta); out(4*j:4*j+3,i) = [sig(1), sig(2), beta(1), beta(2)]
     end do
     deallocate(phi)
  end do
  open(newunit=u, file=trim(dir)//'/cross_sections.dat', status='replace')
  write(u,'(a)',advance='no') '# photon_eV total_rtdlda_Mb total_lda_Mb'
  do j = 1, nsh
     write(u,'(12a)',advance='no') ' ',trim(s%sh(id(j))%name),'_lda ',trim(s%sh(id(j))%name),'_rtdlda ',trim(s%sh(id(j))%name),'_beta_lda ',trim(s%sh(id(j))%name),'_beta_rtdlda'
  end do
  write(u,*)
  do i = 1, ne
     write(u,'(60es24.15e3)') out(:,i)
  end do
  close(u)
  print '(a,i0,a,i0,a)', 'wrote ', ne, ' energies, response grid of ', rs%np, ' points'
end program
