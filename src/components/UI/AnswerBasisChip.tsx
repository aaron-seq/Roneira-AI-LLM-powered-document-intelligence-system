import { Chip } from '@mui/material';
import Description from '@mui/icons-material/Description';
import WarningAmber from '@mui/icons-material/WarningAmber';

interface AnswerBasisChipProps {
    grounded: boolean;
    hasSources: boolean;
    documents: 'your documents' | 'this document';
}

/**
 * Where an answer comes from. The model can misread the pages it was given, so
 * this must never read as a promise that the answer is right.
 */
const AnswerBasisChip = ({ grounded, hasSources, documents }: AnswerBasisChipProps) => {
    const Icon = grounded ? Description : WarningAmber;
    const label = grounded
        ? `Written from ${documents}. Check the cited pages.`
        : hasSources
          ? 'No answer written'
          : `Not supported by ${documents}`;
    return (
        <Chip
            size="small"
            variant="outlined"
            color={grounded ? 'primary' : 'warning'}
            icon={<Icon sx={{ fontSize: 14 }} />}
            label={label}
            sx={{
                // On a phone the sentence needs two lines.
                height: 'auto',
                minHeight: 24,
                // Small chips are monospaced for the document's words; these are ours.
                '& .MuiChip-label': { whiteSpace: 'normal', fontFamily: 'inherit' },
            }}
        />
    );
};

export default AnswerBasisChip;
