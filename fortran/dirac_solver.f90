!=======================================================================
!  dirac_solver : self-consistent relativistic ground state of a
!  spherical atom, of the jellium C60 shell, and of the atom in C60.
!
!  Atomic units. Radial spinor (G,F); density G**2+F**2; energies exclude
!  the rest energy.  The radial Dirac equation is
!     dG/dr = -k/r G + (E-V+2c**2)/c F
!     dF/dr =  k/r F - (E-V)/c G            k = kappa = -(l+1) or l
!  Exchange-correlation: Gunnarsson-Lundqvist LDA.  Each electron's own
!  Hartree and exchange-correlation potential is removed (SIC).
!  All arrays start at index 0, as in the Python port python/relc60/dirac.py,
!  which follows this file line by line.
!=======================================================================
module dirac_solver
  implicit none
  integer, parameter :: dp = kind(1.d0)
  real(dp), parameter :: pi = 3.14159265358979323846_dp
  real(dp), parameter :: HA = 27.211386_dp, MB = 28.0028_dp, C0 = 137.035999_dp

  type :: grid_t                       ! x = ln(r/r0)/a + (r-r0)/b, unit step in x
     integer :: n
     real(dp) :: r0
     real(dp), allocatable :: r(:), rp(:), w(:)      ! radius, dr/dx, integration weight
  end type
  type :: shell_t
     character(8) :: name = ''
     integer  :: k = 0, l = 0, nod = 0
     real(dp) :: q = 0, E = 0, orth = 0
     logical  :: cage = .false.
  end type
  type :: system_t
     type(grid_t) :: gr
     real(dp) :: c = C0, Z = 0
     integer  :: ns = 0, its = 0
     real(dp) :: dE = 0
     type(shell_t), allocatable :: sh(:)
     real(dp), allocatable :: vnuc(:), vext(:), VL(:), rad(:)     ! LDA potential and radial density
     real(dp), allocatable :: U(:,:), G(:,:), F(:,:)              ! (0:n-1, shell)
  end type
contains

  !---------------------------------------------------------------- grid
  subroutine make_grid(g, r0, rmax, a, b)
    type(grid_t), intent(out) :: g
    real(dp), intent(in) :: r0, rmax, a, b
    integer :: n, i, it
    real(dp) :: x, r, f, rn, err
    real(dp), allocatable :: rr(:)
    n = int(log(rmax/r0)/a + (rmax-r0)/b) + 1
    n = n + mod(n+1, 2)
    g%n = n; g%r0 = r0
    allocate(g%r(0:n-1), g%rp(0:n-1), g%w(0:n-1), rr(0:n-1))
    do i = 0, n-1
       rr(i) = exp(min(log(r0)+a*i*0.5_dp, log(rmax)))
    end do
    do it = 1, 200                                 ! Newton iteration for r(x)
       err = 0
       do i = 0, n-1
          x = i; r = rr(i)
          f = log(r/r0)/a + (r-r0)/b - x
          rn = r - f/(1/(a*r)+1/b)
          if (rn <= 0) rn = r/2
          err = max(err, abs(rn/r-1)); rr(i) = rn
       end do
       if (err < 1e-14_dp) exit
    end do
    g%r = rr; g%rp = 1/(1/(a*rr)+1/b); g%w = 1
    g%w(0:2) = [3/8._dp, 7/6._dp, 23/24._dp]; g%w(n-3:n-1) = [23/24._dp, 7/6._dp, 3/8._dp]
    g%w = g%w*g%rp
  end subroutine

  !---------------------------------------------- radial Dirac equation
  pure subroutine deriv(r, rp, V, k, E, c, G, F, dG, dF)
    real(dp), intent(in) :: r, rp, V, E, c, G, F
    integer, intent(in) :: k
    real(dp), intent(out) :: dG, dF
    dG = rp*(-k/r*G + (E-V+2*c*c)/c*F)
    dF = rp*( k/r*F - (E-V)/c*G)
  end subroutine

  !  Outward Adams-Moulton integration (fifth order) from the finite nucleus
  !  to index iend; nodes = number of nodes of G.
  subroutine outward(gr, V, k, E, c, iend, G, F, nodes)
    type(grid_t), intent(in) :: gr
    real(dp), intent(in) :: V(0:), E, c
    integer, intent(in) :: k, iend
    real(dp), intent(inout) :: G(0:), F(0:)
    integer, intent(out) :: nodes
    real(dp) :: hg(0:3), hf(0:3), sg, sf, a, u, vv, d, x, e0
    real(dp), parameter :: b = 251/720._dp
    integer :: i, l
    e0 = E-V(0)
    do i = 0, 3
       x = gr%r(i)/gr%r(0)
       if (k < 0) then
          l = -k-1; G(i) = x**(l+1); F(i) = -e0/(c*(2*l+3))*gr%r(i)*G(i)
       else
          F(i) = x**k; G(i) = (e0+2*c*c)/(c*(2*k+1))*gr%r(i)*F(i)
       end if
       call deriv(gr%r(i), gr%rp(i), V(i), k, E, c, G(i), F(i), hg(i), hf(i))
    end do
    nodes = 0
    do i = 4, iend
       sg = G(i-1) + (646*hg(3)-264*hg(2)+106*hg(1)-19*hg(0))/720
       sf = F(i-1) + (646*hf(3)-264*hf(2)+106*hf(1)-19*hf(0))/720
       a = b*gr%rp(i)*k/gr%r(i); u = b*gr%rp(i)*(E-V(i)+2*c*c)/c; vv = -b*gr%rp(i)*(E-V(i))/c
       d = (1+a)*(1-a)-u*vv
       G(i) = ((1-a)*sg+u*sf)/d; F(i) = ((1+a)*sf+vv*sg)/d
       hg(0:2) = hg(1:3); hf(0:2) = hf(1:3)
       call deriv(gr%r(i), gr%rp(i), V(i), k, E, c, G(i), F(i), hg(3), hf(3))
       if (G(i)*G(i-1) < 0) nodes = nodes+1
    end do
  end subroutine

  !  Inward integration from i1 (last four points: decaying WKB) to index iend.
  subroutine inward(gr, V, k, E, c, i1, iend, G, F)
    type(grid_t), intent(in) :: gr
    real(dp), intent(in) :: V(0:), E, c
    integer, intent(in) :: k, i1, iend
    real(dp), intent(inout) :: G(0:), F(0:)
    real(dp) :: hg(0:3), hf(0:3), sg, sf, a, u, vv, d, s, q, qo
    real(dp), parameter :: b = -251/720._dp
    integer :: i, j, l
    l = merge(k, -k-1, k > 0); s = 0; qo = 0
    do i = i1-3, i1
       q = sqrt(max(2*(V(i)-E)+l*(l+1)/gr%r(i)**2, 1e-8_dp))
       if (i > i1-3) s = s + 0.5_dp*(q+qo)*(gr%r(i)-gr%r(i-1))
       qo = q; G(i) = exp(-s); F(i) = c*(-q+k/gr%r(i))*G(i)/(E-V(i)+2*c*c)
    end do
    do j = 0, 3
       i = i1-j; call deriv(gr%r(i), gr%rp(i), V(i), k, E, c, G(i), F(i), hg(j), hf(j))
    end do
    do i = i1-4, iend, -1
       sg = G(i+1) - (646*hg(3)-264*hg(2)+106*hg(1)-19*hg(0))/720
       sf = F(i+1) - (646*hf(3)-264*hf(2)+106*hf(1)-19*hf(0))/720
       a = b*gr%rp(i)*k/gr%r(i); u = b*gr%rp(i)*(E-V(i)+2*c*c)/c; vv = -b*gr%rp(i)*(E-V(i))/c
       d = (1+a)*(1-a)-u*vv
       G(i) = ((1-a)*sg+u*sf)/d; F(i) = ((1+a)*sf+vv*sg)/d
       hg(0:2) = hg(1:3); hf(0:2) = hf(1:3)
       call deriv(gr%r(i), gr%rp(i), V(i), k, E, c, G(i), F(i), hg(3), hf(3))
    end do
  end subroutine

  !  Bound state with nod nodes of G.  E0 is the first guess.  ok=.false. when
  !  no such state exists.  G,F come back normalised.
  subroutine bound(gr, V, k, nod, E0, Emin, Emax, c, tol, E, G, F, ok)
    type(grid_t), intent(in) :: gr
    real(dp), intent(in) :: V(0:), E0, Emin, Emax, c, tol
    integer, intent(in) :: k, nod
    real(dp), intent(out) :: E, G(0:), F(0:)
    logical, intent(out) :: ok
    real(dp), allocatable :: G2(:), F2(:)
    real(dp) :: lo, hi, s, q, dE, En
    integer :: n, l, it, im, i1, i, nd
    n = gr%n; l = merge(k, -k-1, k > 0); lo = Emin; hi = Emax; E = E0; ok = .false.
    allocate(G2(0:n-1), F2(0:n-1)); G2 = 0; F2 = 0; G = 0; F = 0
    if (.not. (E > lo .and. E < hi)) E = 0.5_dp*(lo+hi)
    do it = 0, 299
       im = -1; i1 = n-1
       do i = n-1, 11, -1                          ! outer classical turning point
          if (V(i)+l*(l+1)/(2*gr%r(i)**2) < E) then
             im = i; exit
          end if
       end do
       if (im < 0) then
          lo = E; E = 0.5_dp*(lo+hi); cycle
       end if
       s = 0; i1 = n-1                             ! cut the tail where it has decayed by exp(-40)
       do i = im, n-1
          q = 2*(V(i)-E)+l*(l+1)/gr%r(i)**2
          if (q > 0) s = s+sqrt(q)*gr%rp(i)
          if (s > 40) then
             i1 = i; exit
          end if
       end do
       if (it == 100) then                         ! not converged: restart, matching further in
          lo = Emin; hi = Emax; E = 0.5_dp*(lo+hi); cycle
       end if
       if (it > 100) im = im-60
       if (im > i1-10) im = i1-10
       if (im < 12) im = 12
       call outward(gr, V, k, E, c, im, G, F, nd)
       call inward(gr, V, k, E, c, i1, im, G2, F2)
       do i = im+1, i1-1
          if (G2(i)*G2(i+1) < 0) nd = nd+1
       end do
       if (nd /= nod) then
          if (nd > nod) then
             hi = E
          else
             lo = E
          end if
          E = 0.5_dp*(lo+hi)
          if (hi-lo < 1e-14_dp*max(1._dp, abs(E))) then
             if (it > 100) return
             lo = Emin; hi = Emax
          end if
          cycle
       end if
       q = G(im)/G2(im)
       G(im+1:i1) = G2(im+1:i1)*q; F(im+1:i1) = F2(im+1:i1)*q; G(i1+1:) = 0; F(i1+1:) = 0
       s = sum(gr%w(0:i1)*(G(0:i1)**2+F(0:i1)**2))
       dE = c*G(im)*(F(im)-F2(im)*q)/s              ! first-order correction from the jump of F
       if (dE > 0) then
          lo = E
       else
          hi = E
       end if
       En = E+dE
       if (abs(dE) < tol*max(1._dp, abs(E))) then
          G = G/sqrt(s); F = F/sqrt(s); E = En; ok = .true.; return
       end if
       if (En <= lo .or. En >= hi) En = 0.5_dp*(lo+hi)
       E = En
    end do
  end subroutine

  !----------------------------------------------------------- potentials
  subroutine vxc(rho, v, dv)                       ! Gunnarsson-Lundqvist; v and dv/drho
    real(dp), intent(in) :: rho(0:)
    real(dp), intent(out) :: v(0:), dv(0:)
    real(dp) :: p, x
    integer :: i
    do i = 0, size(rho)-1
       p = max(rho(i), 1e-30_dp); x = (4*pi*p/3)**(1/3._dp)
       v(i) = -(3*p/pi)**(1/3._dp) - 0.0333_dp*log(1+11.4_dp*x)
       dv(i) = -(3/pi)**(1/3._dp)/3*p**(-2/3._dp) - 0.0333_dp*11.4_dp*x/(3*p)/(1+11.4_dp*x)
    end do
  end subroutine
  subroutine cumulative(g, f, s)                   ! fourth-order running integral
    type(grid_t), intent(in) :: g
    real(dp), intent(in) :: f(0:)
    real(dp), intent(out) :: s(0:)
    real(dp) :: h(0:g%n-1)
    integer :: i, n
    n = g%n; h = f*g%rp; s(0) = 0; s(1) = (9*h(0)+19*h(1)-5*h(2)+h(3))/24
    do i = 2, n-2
       s(i) = s(i-1)+(-h(i-2)+13*h(i-1)+13*h(i)-h(i+1))/24
    end do
    s(n-1) = s(n-2)+(9*h(n-1)+19*h(n-2)-5*h(n-3)+h(n-4))/24
  end subroutine
  subroutine hartree_xc(g, rad, v)                 ! Hartree + xc potential of a radial density
    type(grid_t), intent(in) :: g
    real(dp), intent(in) :: rad(0:)
    real(dp), intent(out) :: v(0:)
    real(dp), dimension(0:g%n-1) :: a, b, x, dx
    call cumulative(g, rad, a); call cumulative(g, rad/g%r, b)
    call vxc(rad/(4*pi*g%r**2), x, dx)
    v = a/g%r + b(g%n-1) - b + x
  end subroutine
  subroutine jellium(g, v)                         ! 240 positive charges between R-D/2 and R+D/2, and the -v0 step
    type(grid_t), intent(in) :: g
    real(dp), intent(out) :: v(0:)
    real(dp), parameter :: R = 6.7_dp, D = 2.8345_dp, Q = 240._dp, v0 = 0.79_dp
    real(dp) :: a, b, rho, x
    integer :: i
    a = R-D/2; b = R+D/2; rho = Q/(4*pi/3*(b**3-a**3))
    do i = 0, g%n-1
       x = g%r(i)
       if (x < a) then
          v(i) = -2*pi*rho*(b*b-a*a)
       else if (x < b) then
          v(i) = -2*pi*rho*(b*b-x*x/3-2*a**3/(3*x))
       else
          v(i) = -Q/x
       end if                                      ! the step is averaged over a grid cell
       v(i) = v(i)-v0*(min(max((x-a)/g%rp(i)+0.5_dp,0._dp),1._dp)-min(max((x-b)/g%rp(i)+0.5_dp,0._dp),1._dp))
    end do
  end subroutine

  !------------------------------------------------------ building systems
  !  atom: 'Xe','Kr','Ar','H' or '' ; holes: electrons taken from the outermost
  !  shell; cage_holes: electrons taken from the C60 HOMO (pi band, l=5).
  subroutine setup(s, gr, c, atom, holes, cage, cage_holes)
    type(system_t), intent(out) :: s
    type(grid_t), intent(in) :: gr
    real(dp), intent(in) :: c, holes, cage_holes
    character(*), intent(in) :: atom
    logical, intent(in) :: cage
    character(3), parameter :: nm(17) = ['1s ','2s ','2p-','2p+','3s ','3p-','3p+','3d-','3d+','4s ','4p-','4p+','4d-','4d+','5s ','5p-','5p+']
    integer, parameter :: kk(17) = [-1,-1,1,-2,-1,1,-2,2,-3,-1,1,-2,2,-3,-1,1,-2]
    real(dp) :: A, Rn, v(0:gr%n-1), qq
    integer :: i, j, l, m, band, na, lm
    type(shell_t) :: t(80)
    s%gr = gr; s%c = c; na = 0; A = 1
    select case (trim(atom))
    case ('');  na = 0
    case ('H');  na = 1;  s%Z = 1;  A = 1.008_dp
    case ('Ar'); na = 7;  s%Z = 18; A = 39.95_dp
    case ('Kr'); na = 12; s%Z = 36; A = 83.8_dp
    case ('Xe'); na = 17; s%Z = 54; A = 131.29_dp
    case default; stop 'unknown atom'
    end select
    allocate(s%vnuc(0:gr%n-1), s%vext(0:gr%n-1)); s%vnuc = 0
    do i = 1, na
       t(i)%name = trim(atom)//trim(nm(i)); t(i)%k = kk(i); t(i)%l = merge(kk(i), -kk(i)-1, kk(i) > 0)
       t(i)%q = 2*abs(kk(i)); j = index('12345', nm(i)(1:1)); t(i)%nod = j-t(i)%l-1
    end do
    if (atom == 'H') t(1)%q = 1
    if (na > 0) then
       t(na)%q = t(na)%q-holes
       Rn = 1.2e-5_dp*A**(1/3._dp)/0.529177_dp                 ! uniformly charged nucleus
       where (gr%r < Rn)
          s%vnuc = -s%Z/(2*Rn)*(3-(gr%r/Rn)**2)
       elsewhere
          s%vnuc = -s%Z/gr%r
       end where
    end if
    s%vext = s%vnuc; m = na
    if (cage) then
       call jellium(gr, v); s%vext = s%vext+v
       do band = 1, 2                                           ! sigma: l=0..9 (18 in l=9); pi: l=0..5 (10 in l=5)
          lm = merge(9, 5, band == 1)
          do l = 0, lm
             qq = 2*(2*l+1); if (l == lm) qq = merge(18._dp, 10._dp-cage_holes, band == 1)
             do j = 1, 2
                if (l == 0 .and. j == 1) cycle
                m = m+1; t(m)%l = l; t(m)%k = merge(l, -l-1, j == 1); t(m)%cage = .true.; t(m)%nod = band-1
                t(m)%q = qq*2*abs(t(m)%k)/(2*(2*l+1))
                write(t(m)%name,'(a,a,i0,a)') 'C', merge('s','p',band==1), l, trim(merge(' ',merge('-','+',j==1),l==0))
             end do
          end do
       end do
    end if
    s%ns = m; allocate(s%sh(m)); s%sh = t(1:m)
  end subroutine

  subroutine solve_state(s, V, k, nod, E0, E, G, F, ok)
    type(system_t), intent(in) :: s
    real(dp), intent(in) :: V(0:), E0
    integer, intent(in) :: k, nod
    real(dp), intent(out) :: E, G(0:), F(0:)
    logical, intent(out) :: ok
    call bound(s%gr, V, k, nod, E0, max(minval(V), -s%Z**2*0.75_dp-6), -1e-4_dp, s%c, 1e-11_dp, E, G, F, ok)
  end subroutine

  subroutine orbital_potentials(s, G, F, U)        ! LDA potential minus each electron's own contribution
    type(system_t), intent(in) :: s
    real(dp), intent(in) :: G(0:,:), F(0:,:)
    real(dp), intent(out) :: U(0:,:)
    real(dp), dimension(0:s%gr%n-1) :: rad, v, own
    integer :: i
    rad = 0
    do i = 1, s%ns
       rad = rad+s%sh(i)%q*(G(:,i)**2+F(:,i)**2)
    end do
    call hartree_xc(s%gr, rad, v); v = v+s%vext
    !$omp parallel do private(own)
    do i = 1, s%ns
       call hartree_xc(s%gr, G(:,i)**2+F(:,i)**2, own); U(:,i) = v-own
    end do
  end subroutine

  !  Self-consistency with Anderson mixing.  With G0,F0,E0 present the orbitals start
  !  there and each is followed by its overlap with that parent (atom inside the cage).
  subroutine scf(s, tol, maxit, mix, G0, F0, E0)
    type(system_t), intent(inout) :: s
    real(dp), intent(in) :: tol, mix
    integer, intent(in) :: maxit
    real(dp), intent(in), optional :: G0(0:,:), F0(0:,:), E0(:)
    integer, parameter :: hist = 8
    real(dp), allocatable :: X(:,:,:), R(:,:,:), G(:,:), F(:,:), Go(:,:), Fo(:,:), U(:,:), Un(:,:), Rb(:,:)
    real(dp), dimension(0:s%gr%n-1) :: v, rad, wt, g2, f2, gb, fb
    real(dp) :: E(s%ns), Eo(s%ns), A(hist,hist), b(hist), e2, eb, best, ov, tr
    integer :: n, ns, it, i, j, k, m, nn, nb
    logical :: follow, ok, okb
    n = s%gr%n; ns = s%ns; follow = present(G0)
    allocate(X(0:n-1,ns,hist), R(0:n-1,ns,hist), G(0:n-1,ns), F(0:n-1,ns), Go(0:n-1,ns), Fo(0:n-1,ns), U(0:n-1,ns), Un(0:n-1,ns), Rb(0:n-1,ns))
    if (follow) then
       Go = G0; Fo = F0; E = E0; call orbital_potentials(s, Go, Fo, U)
    else
       E = -1
       if (.not. s%sh(1)%cage) then                ! screened nucleus
          v = s%vnuc
          if (s%Z > 1) then
             rad = s%gr%r/(0.8853_dp*s%Z**(-1/3._dp)); v = v*max((s%Z-1)/(1+0.6_dp*sqrt(rad)+0.4_dp*rad)**3+1, 1._dp)/s%Z
          end if
       else                                        ! uniform electron shell
          rad = merge(1._dp, 0._dp, abs(s%gr%r-6.7_dp) < 1.6_dp)*s%gr%r**2; rad = rad*240/sum(s%gr%w*rad)
          call hartree_xc(s%gr, rad, v); v = v+s%vext
       end if
       do i = 1, ns
          U(:,i) = v
       end do
    end if
    wt = sqrt(s%gr%rp*s%gr%r**2/(1+s%gr%r**2)); m = 0
    do it = 0, maxit-1
       Eo = E; if (it == 0) Eo = 0
       !$omp parallel do private(eb,gb,fb,okb,best,nb,nn,e2,g2,f2,ok,ov) schedule(dynamic)
       do i = 1, ns
          call solve_state(s, U(:,i), s%sh(i)%k, s%sh(i)%nod, E(i), eb, gb, fb, okb)
          if (follow) then
             best = -1; nb = s%sh(i)%nod; if (okb) best = sum(s%gr%w*(gb*G0(:,i)+fb*F0(:,i)))**2
             if (best < 0.9_dp) then
                do nn = 0, 9
                   if (nn == s%sh(i)%nod) cycle
                   call solve_state(s, U(:,i), s%sh(i)%k, nn, -1._dp, e2, g2, f2, ok)
                   if (.not. ok) cycle
                   ov = sum(s%gr%w*(g2*G0(:,i)+f2*F0(:,i)))**2
                   if (ov > best) then
                      best = ov; nb = nn; eb = e2; gb = g2; fb = f2; okb = .true.
                   end if
                end do
             end if
             s%sh(i)%nod = nb
          end if
          if (.not. okb) then
             if (it == 0 .and. .not. follow) stop 'scf: a state was not found'
             gb = Go(:,i); fb = Fo(:,i); eb = E(i)
          end if
          if (it > 0 .or. follow) then
             if (sum(s%gr%w*gb*Go(:,i)) < 0) then
                gb = -gb; fb = -fb
             end if
          end if
          G(:,i) = gb; F(:,i) = fb; E(i) = eb
       end do
       if (follow) then                            ! cage orbitals orthogonal to the atomic ones of the same kappa
          do i = 1, ns
             if (.not. s%sh(i)%cage) cycle
             do j = 1, ns
                if (s%sh(j)%cage .or. s%sh(j)%k /= s%sh(i)%k) cycle
                ov = sum(s%gr%w*(G(:,i)*G(:,j)+F(:,i)*F(:,j))); G(:,i) = G(:,i)-ov*G(:,j); F(:,i) = F(:,i)-ov*F(:,j)
             end do
             ov = sqrt(sum(s%gr%w*(G(:,i)**2+F(:,i)**2))); G(:,i) = G(:,i)/ov; F(:,i) = F(:,i)/ov; s%sh(i)%orth = 1-ov**2
          end do
       end if
       Go = G; Fo = F
       call orbital_potentials(s, G, F, Un)
       s%dE = maxval(abs(E-Eo)); s%its = it+1
       if (m == hist) then
          X(:,:,1:hist-1) = X(:,:,2:hist); R(:,:,1:hist-1) = R(:,:,2:hist); m = hist-1
       end if
       m = m+1; X(:,:,m) = U; R(:,:,m) = Un-U; Un = X(:,:,m); Rb = R(:,:,m)
       if (m > 1 .and. it >= 4) then
          do i = 1, m-1
             do j = 1, i
                A(i,j) = 0
                do k = 1, ns
                   A(i,j) = A(i,j)+sum((R(:,k,m)-R(:,k,i))*(R(:,k,m)-R(:,k,j))*wt**2)
                end do
                A(j,i) = A(i,j)
             end do
             b(i) = 0
             do k = 1, ns
                b(i) = b(i)+sum((R(:,k,m)-R(:,k,i))*R(:,k,m)*wt**2)
             end do
          end do
          tr = 0
          do i = 1, m-1
             tr = tr+A(i,i)
          end do
          do i = 1, m-1
             A(i,i) = A(i,i)+1e-12_dp*tr
          end do
          call solve_real(A, b, m-1)
          do k = 1, m-1
             Un = Un+b(k)*(X(:,:,k)-X(:,:,m)); Rb = Rb+b(k)*(R(:,:,k)-R(:,:,m))
          end do
       end if
       U = Un+mix*Rb
       if (s%dE < tol .and. it > 3) exit
    end do
    s%G = G; s%F = F; s%U = U; s%sh%E = E
    allocate(s%rad(0:n-1), s%VL(0:n-1)); s%rad = 0
    do i = 1, ns
       s%rad = s%rad+s%sh(i)%q*(G(:,i)**2+F(:,i)**2)
    end do
    call hartree_xc(s%gr, s%rad, s%VL); s%VL = s%VL+s%vext
  end subroutine

  subroutine solve_real(A, b, n)                   ! Gaussian elimination with partial pivoting
    real(dp), intent(inout) :: A(:,:), b(:)
    integer, intent(in) :: n
    integer :: i, j, p
    real(dp) :: t(size(A,2)), f
    do i = 1, n
       p = i-1+maxloc(abs(A(i:n,i)),1)
       t = A(i,:); A(i,:) = A(p,:); A(p,:) = t; f = b(i); b(i) = b(p); b(p) = f
       do j = i+1, n
          f = A(j,i)/A(i,i); A(j,i:n) = A(j,i:n)-f*A(i,i:n); b(j) = b(j)-f*b(i)
       end do
    end do
    do i = n, 1, -1
       b(i) = (b(i)-sum(A(i,i+1:n)*b(i+1:n)))/A(i,i)
    end do
  end subroutine

  !  Ground state of the requested system.  For an atom in C60 the free atom and the
  !  empty cage are solved first and supply the starting orbitals.
  subroutine ground_state(s, gr, c, atom, holes, cage, cage_holes, tol, maxit, mix)
    type(system_t), intent(out) :: s
    type(grid_t), intent(in) :: gr
    real(dp), intent(in) :: c, holes, cage_holes, tol, mix
    character(*), intent(in) :: atom
    logical, intent(in) :: cage
    integer, intent(in) :: maxit
    type(system_t) :: a, e
    real(dp), allocatable :: G0(:,:), F0(:,:), E0(:)
    integer :: na
    call setup(s, gr, c, atom, holes, cage, cage_holes)
    if (.not. (cage .and. atom /= '')) then
       call scf(s, tol, maxit, mix); return
    end if
    call setup(a, gr, c, atom, holes, .false., 0._dp); call scf(a, tol, maxit, mix)
    call setup(e, gr, c, '', 0._dp, .true., 0._dp);    call scf(e, tol, maxit, mix)
    na = a%ns; allocate(G0(0:gr%n-1,s%ns), F0(0:gr%n-1,s%ns), E0(s%ns))
    G0(:,1:na) = a%G; G0(:,na+1:) = e%G; F0(:,1:na) = a%F; F0(:,na+1:) = e%F
    E0(1:na) = a%sh%E; E0(na+1:) = e%sh%E
    call scf(s, tol, maxit, mix, G0, F0, E0)
  end subroutine

  !------------------------------------------------------------ files
  subroutine write_state(s, dir)
    type(system_t), intent(in) :: s
    character(*), intent(in) :: dir
    integer :: u, i
    open(newunit=u, file=trim(dir)//'/ground_state.bin', access='stream', form='unformatted', status='replace')
    write(u) s%gr%n, s%ns, s%c, s%Z, s%gr%r, s%gr%rp, s%gr%w, s%VL, s%rad
    do i = 1, s%ns
       write(u) s%sh(i)%name, s%sh(i)%k, s%sh(i)%nod, merge(1,0,s%sh(i)%cage), 0, s%sh(i)%q, s%sh(i)%E, s%U(:,i), s%G(:,i), s%F(:,i)
    end do
    close(u)
    open(newunit=u, file=trim(dir)//'/levels.dat', status='replace')
    write(u,'(a)') '# shell kappa nodes occupation energy_hartree energy_eV'
    do i = 1, s%ns
       write(u,'(a8,2i5,f10.4,2f24.14)') s%sh(i)%name, s%sh(i)%k, s%sh(i)%nod, s%sh(i)%q, s%sh(i)%E, s%sh(i)%E*HA
    end do
    close(u)
    open(newunit=u, file=trim(dir)//'/potential.dat', status='replace')
    write(u,'(a)') '# r_bohr lda_potential_hartree radial_density'
    do i = 0, s%gr%n-1
       write(u,'(3es25.16e3)') s%gr%r(i), s%VL(i), s%rad(i)
    end do
    close(u)
  end subroutine
  subroutine read_state(s, dir)
    type(system_t), intent(out) :: s
    character(*), intent(in) :: dir
    integer :: u, i, n, ic, dum
    open(newunit=u, file=trim(dir)//'/ground_state.bin', access='stream', form='unformatted', status='old')
    read(u) n, s%ns, s%c, s%Z; s%gr%n = n
    allocate(s%gr%r(0:n-1), s%gr%rp(0:n-1), s%gr%w(0:n-1), s%VL(0:n-1), s%rad(0:n-1), s%sh(s%ns), s%U(0:n-1,s%ns), s%G(0:n-1,s%ns), s%F(0:n-1,s%ns))
    read(u) s%gr%r, s%gr%rp, s%gr%w, s%VL, s%rad
    do i = 1, s%ns
       read(u) s%sh(i)%name, s%sh(i)%k, s%sh(i)%nod, ic, dum, s%sh(i)%q, s%sh(i)%E, s%U(:,i), s%G(:,i), s%F(:,i)
       s%sh(i)%cage = ic == 1; s%sh(i)%l = merge(s%sh(i)%k, -s%sh(i)%k-1, s%sh(i)%k > 0)
    end do
    close(u)
  end subroutine
end module
