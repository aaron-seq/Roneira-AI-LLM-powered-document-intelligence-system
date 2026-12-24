import { Button, Container, Typography } from '@mui/material';
import { Link } from 'react-router-dom';

const NotFound = () => (
    <Container component="main" maxWidth="sm" sx={{ mt: 8 }}>
        <Typography variant="h1" gutterBottom>
            Page not found
        </Typography>
        <Typography color="text.secondary" sx={{ mb: 3 }}>
            There is nothing at this address.
        </Typography>
        <Button component={Link} to="/dashboard" variant="contained">
            Go to dashboard
        </Button>
    </Container>
);

export default NotFound;
