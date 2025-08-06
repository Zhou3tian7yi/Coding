%disorder
function spin2_dis = disorder(nn_x,nn_y,dx,V0,corr_length)
dis = V0.*randn(nn_x,nn_y); NN = nn_x*nn_y;
% corr_length = 1;
fft_dis = fftshift(fft2(dis));
kx = ((1-nn_x/2:nn_x-nn_x/2))*(pi/(nn_x*dx));   ky = ((1-nn_y/2:nn_y-nn_y/2) )*(pi/(nn_x*dx));
[kY,kX] = meshgrid(ky,kx);
corr_fft =  fft_dis.*exp(-(kX.*(corr_length/pi)).^2-(kY.*(corr_length/pi)).^2)  ;
corr_dis = real( ifft2(fftshift(corr_fft)) ) ;
% spin2_dis = [reshape(corr_dis,NN,1);reshape(corr_dis,NN,1)];
% spin2_dis = reshape(spin2_dis,2*nn_x*nn_y,1);
spin2_dis =corr_dis;
end %pcolor(real(corr_dis)); shading flat; colorbar