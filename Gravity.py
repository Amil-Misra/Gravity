import pygame
import numpy as np
import math
from typing import List

# Constants
G = 100  # Gravitational constant (scaled for simulation)
WIDTH = 1200
HEIGHT = 800
FPS = 100
DT = 0.01  # Time step

def random_color():
    """Generate a random bright RGB color"""
    return (
        np.random.randint(50, 255),
        np.random.randint(50, 255),
        np.random.randint(50, 255)
    )

class Body:
    """Represents a celestial body with mass and position in 2D space"""
    
    def __init__(self, x, y, vx, vy, mass, radius, color):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.mass = mass
        self.radius = radius
        self.color = color
        self.ax = 0
        self.ay = 0
        self.trail = []  # Store previous positions for trail effect
        self.max_trail_length = 200
        self.selected = False
    
    def apply_force(self, fx, fy):
        """Apply force and calculate acceleration (F = ma)"""
        self.ax = fx / self.mass
        self.ay = fy / self.mass
    
    def update_velocity(self, dt):
        """Update velocity based on acceleration"""
        self.vx += self.ax * dt
        self.vy += self.ay * dt
        
        # Apply damping to prevent energy buildup
        damping = 0.999
        self.vx *= damping
        self.vy *= damping
    
    def update_position(self, dt):
        """Update position based on velocity"""
        self.x += self.vx * dt
        self.y += self.vy * dt
        
        wrapped = False
        
        # Wrap around screen edges
        if self.x < 0:
            self.x = WIDTH
            wrapped = True
        elif self.x > WIDTH:
            self.x = 0
            wrapped = True
        
        if self.y < 0:
            self.y = HEIGHT
            wrapped = True
        elif self.y > HEIGHT:
            self.y = 0
            wrapped = True
        
        # Clear trail if wrapped to avoid long lines across screen
        if wrapped:
            self.trail.clear()
        
        # Add to trail
        self.trail.append((int(self.x), int(self.y)))
        if len(self.trail) > self.max_trail_length:
            self.trail.pop(0)
    
    def calculate_distance(self, other):
        """Calculate distance to another body"""
        dx = other.x - self.x
        dy = other.y - self.y
        return math.sqrt(dx**2 + dy**2)
    
    def is_clicked(self, mx, my):
        """Check if mouse click is inside this body"""
        dx = mx - self.x
        dy = my - self.y
        return dx * dx + dy * dy <= self.radius * self.radius

    
    def draw(self, surface):
        """Draw the body and its trail"""
        # Draw trail
        if len(self.trail) > 1:
            trail_color = tuple(int(c * 0.4) for c in self.color)
            pygame.draw.lines(surface, trail_color, False, self.trail, 1)
        
        # Draw body
        pygame.draw.circle(surface, self.color, (int(self.x), int(self.y)), self.radius)

class GravitySimulator:
    """Main gravity simulation class"""
    
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("2D Gravity Simulator")
        self.clock = pygame.time.Clock()
        self.running = True
        self.paused = False
        self.bodies: List[Body] = []
        self.font = pygame.font.Font(None, 24)
        self.selected_body = None
        
        self._create_default_bodies()
    
    def _create_default_bodies(self):
        """Create some initial bodies for the simulation"""
        # Central massive body
        self.add_body(
            x=WIDTH // 2,
            y=HEIGHT // 2,
            vx=0,
            vy=0,
            mass=1000,
            radius=15,
            color=(255, 200, 0)
        )
        
        # Orbiting body 1
        self.add_body(
            x=WIDTH // 2 + 200,
            y=HEIGHT // 2,
            vx=0,
            vy=150,
            mass=50,
            radius=8,
            color=(100, 150, 255)
        )
        
        # Orbiting body 2
        self.add_body(
            x=WIDTH // 2 - 150,
            y=HEIGHT // 2,
            vx=0,
            vy=-180,
            mass=40,
            radius=7,
            color=(150, 255, 100)
        )
        
        # Random debris
        np.random.seed(42)
        for _ in range(5):
            x = np.random.uniform(100, WIDTH - 100)
            y = np.random.uniform(100, HEIGHT - 100)
            vx = np.random.uniform(-50, 50)
            vy = np.random.uniform(-50, 50)
            mass = np.random.uniform(10, 50)
            radius = max(3, int(mass / 10))
            color = (
                np.random.randint(100, 255),
                np.random.randint(100, 255),
                np.random.randint(100, 255)
            )
            self.add_body(x, y, vx, vy, mass, radius, color)
    
    def add_body(self, x, y, vx, vy, mass, radius, color):
        """Creates a new Body object and adds it to the simulation.

            x, y      → starting position
            vx, vy    → initial velocity
            mass      → affects gravity strength
            radius    → visual size + collision size
            color     → RGB tuple for drawing"""
        
        body = Body(x, y, vx, vy, mass, radius, color)
        self.bodies.append(body)
    
    def calculate_forces(self):
        """Calculate gravitational forces on all bodies"""
        for body in self.bodies:
            fx, fy = 0, 0
            
            for other in self.bodies:
                if body is other:
                    continue
                
                # Calculate distance and avoid division by zero
                dx = other.x - body.x
                dy = other.y - body.y
                dist_sq = dx**2 + dy**2
                dist = math.sqrt(dist_sq)
                
                if dist < body.radius + other.radius:
                    # Simple collision: merge bodies
                    self._merge_bodies(body, other)
                    continue
                
                if dist < 10:  # Minimum distance to prevent extreme forces
                    dist = 10
                
                # F = G * m1 * m2 / r^2
                force = G * body.mass * other.mass / (dist_sq + 1)
                
                # Force components
                fx += force * dx / dist
                fy += force * dy / dist
            
            body.apply_force(fx, fy)
    
    def _merge_bodies(self, body1, body2):
        """Merge two bodies in collision"""
        # Combine mass
        new_mass = body1.mass + body2.mass
        
        # Combine position (weighted by mass)
        new_x = (body1.x * body1.mass + body2.x * body2.mass) / new_mass
        new_y = (body1.y * body1.mass + body2.y * body2.mass) / new_mass
        
        # Combine velocity (conserve momentum)
        new_vx = (body1.vx * body1.mass + body2.vx * body2.mass) / new_mass
        new_vy = (body1.vy * body1.mass + body2.vy * body2.mass) / new_mass
        
        body1.x = new_x
        body1.y = new_y
        body1.vx = new_vx
        body1.vy = new_vy
        body1.mass = new_mass
        body1.radius = max(body1.radius, body2.radius)
        
        if body2 in self.bodies:
            self.bodies.remove(body2)
    
    def update(self, dt):
        """Update simulation for one time step"""
        if not self.paused:
            self.calculate_forces()
            
            for body in self.bodies:
                body.update_velocity(dt)
                body.update_position(dt)
    
    def handle_events(self):
        """Handle user input"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    self.paused = not self.paused
                elif event.key == pygame.K_c:
                    self.bodies.clear()
                    self._create_default_bodies()
                elif event.key == pygame.K_r:
                    self.bodies.clear()
                elif event.key == pygame.K_ESCAPE:
                    self.running = False
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:  # Left click
                    x, y = pygame.mouse.get_pos()

                    # Check which number key is held to choose mass
                    keys = pygame.key.get_pressed()

                    if keys[pygame.K_1]:
                        mass = 10
                    elif keys[pygame.K_2]:
                        mass = 30
                    elif keys[pygame.K_3]:
                        mass = 100
                    else:
                        mass = 20  # default mass

                    # Radius scales with mass (visual clarity)
                    radius = max(4, int(math.sqrt(mass)))

                    # Random color for each new body
                    color = random_color()

                    # Add the new body
                    self.add_body(x, y, 0, 0, mass, radius, color)

    
    def draw(self):
        """Render the simulation"""
        self.screen.fill((10, 10, 20))  # Dark background
        
        # Draw bodies
        for body in self.bodies:
            body.draw(self.screen)
        
        # Draw info text
        info_texts = [
            f"Bodies: {len(self.bodies)}",
            f"FPS: {int(self.clock.get_fps())}",
            "SPACE: Pause | C: Reset | R: Clear | ESC: Quit",
            "Click: Add body"
        ]
        
        status = "PAUSED" if self.paused else "RUNNING"
        info_texts.insert(0, f"Status: {status}")
        
        for i, text in enumerate(info_texts):
            surf = self.font.render(text, True, (200, 200, 200))
            self.screen.blit(surf, (10, 10 + i * 25))
        
        for body in self.bodies:
            body.draw(self.screen)

            if self.paused:
                mass_text = self.font.render(
                    f"{int(body.mass)}",
                    True,
                    (220, 220, 220)
                )
                self.screen.blit(
                    mass_text,
                    (body.x - mass_text.get_width() // 2,
                    body.y - body.radius - 18)
                )

        
        pygame.display.flip()
    
    def run(self):
        """Main simulation loop"""
        while self.running:
            self.handle_events()
            self.update(DT)
            self.draw()
            self.clock.tick(FPS)
        
        pygame.quit()



if __name__ == "__main__":
    simulator = GravitySimulator()
    simulator.run()
