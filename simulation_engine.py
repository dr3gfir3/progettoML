import taichi as ti
import numpy as np
import math

@ti.data_oriented
class SimulationEngine:
    def __init__(self, size=512):
        self.size = size
        
                                   
        self.f = ti.field(dtype=ti.f32, shape=(9, size, size))
        self.f_new = ti.field(dtype=ti.f32, shape=(9, size, size))
        self.rho = ti.field(dtype=ti.f32, shape=(size, size))
        self.v = ti.Vector.field(2, dtype=ti.f32, shape=(size, size))
        self.walls = ti.field(dtype=ti.i32, shape=(size, size))                  
        
                                 
        self.conc = ti.field(dtype=ti.f32, shape=(size, size))
        self.conc_new = ti.field(dtype=ti.f32, shape=(size, size))
        self.source = ti.field(dtype=ti.f32, shape=(size, size))
        
                    
        self.diffusivity = ti.field(dtype=ti.f32, shape=())
        self.decay_rate = ti.field(dtype=ti.f32, shape=())
        
                       
        self.w = ti.field(dtype=ti.f32, shape=9)
        self.e = ti.Vector.field(2, dtype=ti.i32, shape=9)
        self.opp = ti.field(dtype=ti.i32, shape=9)
        
        self.setup_lbm()
        self.reset()
        
    def setup_lbm(self):
        w_np = np.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36], dtype=np.float32)
        dirs = [[0,0], [1,0], [-1,0], [0,1], [0,-1], [1,1], [-1,1], [-1,-1], [1,-1]]
        opps = [0, 2, 1, 4, 3, 7, 8, 5, 6]
        
        for i in range(9):
             self.w[i] = w_np[i]
             self.e[i] = ti.Vector(dirs[i])
             self.opp[i] = opps[i]

    @ti.kernel
    def reset(self):
        self.diffusivity[None] = 0.0
        self.decay_rate[None] = 0.0
        for i, j in self.rho:
            self.rho[i, j] = 1.0
            self.v[i, j] = [0.0, 0.0]
            self.conc[i, j] = 0.0
            self.source[i, j] = 0.0
            for k in range(9):
                self.f[k, i, j] = self.get_eq(k, 1.0, ti.Vector([0.0, 0.0]))

    @ti.func
    def get_eq(self, k, rho, v):
        eu = self.e[k].dot(v)
        uv = v.dot(v)
        return self.w[k] * rho * (1 + 3*eu + 4.5*eu**2 - 1.5*uv)

                         
    @ti.kernel
    def apply_hvac_force(self, x: ti.i32, y: ti.i32, vx: ti.f32, vy: ti.f32, radius: ti.f32):
        for i, j in self.rho:
            dx = float(j - x)
            dy = float(i - y)
            if dx*dx + dy*dy <= radius*radius:
                if self.walls[i, j] == 0:
                    self.v[i, j] = [vx, vy]
                    self.rho[i, j] = 1.0
                    for k in range(9):
                        self.f[k, i, j] = self.get_eq(k, 1.0, self.v[i, j])

                                                            
    @ti.kernel
    def apply_sink_force(self, x: ti.i32, y: ti.i32, strength: ti.f32, radius: ti.f32):
         for i, j in self.rho:
            dx = float(j - x)
            dy = float(i - y)
            dist2 = dx*dx + dy*dy
            if dist2 <= radius*radius and dist2 > 0:
                if self.walls[i, j] == 0:
                                            
                    dir_x = -dx                  
                    dir_y = -dy                  
                               
                    inv_dist = 1.0 / ti.sqrt(dist2)
                    vx = dir_x * inv_dist * strength
                    vy = dir_y * inv_dist * strength
                    
                    self.v[i, j] = [vx, vy]
                    self.rho[i, j] = 1.0
                    for k in range(9):
                        self.f[k, i, j] = self.get_eq(k, 1.0, self.v[i, j])

    @ti.kernel
    def lbm_step(self, omega: ti.f32):
                
        for k, i, j in self.f:
            src_i = i - self.e[k][1]
            src_j = j - self.e[k][0]
            src_i = ti.max(0, ti.min(self.size-1, src_i))
            src_j = ti.max(0, ti.min(self.size-1, src_j))
            self.f_new[k, i, j] = self.f[k, src_i, src_j]

                
        for k, i, j in self.f:
            if self.walls[i, j] == 1:
                self.f_new[k, i, j] = self.f[self.opp[k], i, j]

                 
        for i, j in self.rho:
            if self.walls[i, j] == 0:
                rho = 0.0
                v = ti.Vector([0.0, 0.0])
                for k in range(9):
                    val = self.f_new[k, i, j]
                    rho += val
                    v += self.e[k].cast(ti.f32) * val
                
                if rho > 0: v /= rho
                if v.norm() > 0.6: v = v.normalized() * 0.6

                self.rho[i, j] = rho
                self.v[i, j] = v

                for k in range(9):
                    feq = self.get_eq(k, rho, v)
                    self.f[k, i, j] = self.f_new[k, i, j] * (1 - omega) + feq * omega
    
                              
    @ti.func
    def sample_c(self, i, j):
        i = ti.max(0, ti.min(self.size-1, i))
        j = ti.max(0, ti.min(self.size-1, j))
        return self.conc[i, j]

    @ti.kernel
    def advect_diffuse(self, dt: ti.f32):
        diff = self.diffusivity[None] * dt
        decay = self.decay_rate[None] * dt
        
        for i, j in self.conc:
            if self.walls[i, j] == 0:
                c = self.conc[i, j]
                
                           
                c_up = self.sample_c(i+1, j)
                c_down = self.sample_c(i-1, j)
                c_right = self.sample_c(i, j+1)
                c_left = self.sample_c(i, j-1)
                
                lap = c_up + c_down + c_right + c_left - 4*c
                
                                  
                vx = self.v[i, j][0] * dt
                vy = self.v[i, j][1] * dt
                
                adv_x = 0.0
                if vx > 0: adv_x = vx * (c - c_left)
                else:      adv_x = vx * (c_right - c)
                
                adv_y = 0.0
                if vy > 0: adv_y = vy * (c_down - c)                                                          
                else:      adv_y = vy * (c - c_up)                                              
                                                            
                                                                         
                                                                            
                                                                              
                                                   
                               
                                                         
                                                             
                                                             
                                                                                    
                                                           
                                             
                                                            
                                                  
                                                        
                                                      
                                                     
                                                   
                
                                             
                                                                
                                                              
                                  
                
                src = self.source[i, j] * dt
                c_new = c + diff*lap - (adv_x + adv_y) - decay*c + src
                
                if c_new < 0: c_new = 0.0
                self.conc_new[i, j] = c_new
            else:
                self.conc_new[i, j] = 0.0
        
        for i, j in self.conc:
            self.conc[i, j] = self.conc_new[i, j]

    @ti.kernel
    def add_source_blob(self, x: ti.i32, y: ti.i32, radius: ti.f32, amount: ti.f32):
        for i, j in self.conc:
            if (float(j)-x)**2 + (float(i)-y)**2 <= radius**2:
                 if self.walls[i, j] == 0:
                     self.conc[i, j] += amount

                     
    def set_walls(self, wall_grid):
        self.walls.from_numpy(wall_grid.astype(np.int32))
    
    def set_params(self, diff, decay):
        self.diffusivity[None] = diff
        self.decay_rate[None] = decay

    def get_velocity(self):
        return self.v.to_numpy()

    def get_concentration(self):
        return self.conc.to_numpy()

