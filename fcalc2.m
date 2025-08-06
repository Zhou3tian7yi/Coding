            %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
            
            % dY = gradient of differential equation
            function dY = fcalc2(t,Y,Ek,Om1,Om2,Vxy,Fx, Zman, Nx,Ny,hbar,tau)
            % Calculate right-hand side of differential equation
            NN = Nx*Ny;

            Yp = reshape(Y(1:NN),Ny,Nx);  Ym = reshape(Y(1+NN:NN+NN),Ny,Nx);

            
             
            kinetic_p = reshape(ifft2( (Ek + Zman/2) .*fft2(Yp)), Nx*Ny,1);
            offdia_p = reshape(ifft2( (Om1 + 1i.*Om2) .*fft2(Ym)), Nx*Ny,1);

            kinetic_m = reshape(ifft2( (Ek - Zman/2) .*fft2(Ym)), Nx*Ny,1);
            offdia_m = reshape(ifft2( (Om1 - 1i.*Om2) .*fft2(Yp)), Nx*Ny,1);
            
            dYp = (-1i/hbar)*(kinetic_p + offdia_p + Vxy.*reshape(Yp,NN,1) + Fx.*exp(-(t/tau)^2) );
            dYm = (-1i/hbar)*(kinetic_m + offdia_m + Vxy.*reshape(Ym,NN,1) + Fx.*exp(-(t/tau)^2) );

            dY = [dYp;dYm];
            end

            